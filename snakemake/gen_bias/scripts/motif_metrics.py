#!/usr/bin/env ipython

from collections import defaultdict
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from snakemake.iocontainers import snakemake

import numpy as np
import polars as pl
import scipy.spatial.distance as spd
from numba import jit
from scipy import stats


@jit(nopython=True)
def _drop_one_overlap(arr):
    result = np.repeat(True, len(arr))
    sec = arr["_end"]
    fail = arr["_start"] < np.insert(sec[:-1], 0, -1)
    if not fail.any():
        return False, result
    first_loc = np.argwhere(fail).min()
    result[first_loc] = False
    return True, result


@jit(nopython=True)
def _drop_overlaps(arr):
    """
    Iteratively drop overlapping rows from `df`, keeping the first

    Notes
    -----
    This must be carried out iteratively because otherwise we may
    remove rows that are only considered overlapping because of an
    "linking" overlapping row
    """
    dropped, mask = _drop_one_overlap(arr)
    arr = arr[mask]
    while dropped:
        dropped, mask = _drop_one_overlap(arr)
        arr = arr[mask]
    return arr


def drop_overlaps(
    df: pl.DataFrame,
    group: str | None = None,
    start_col: str = "start",
    end_col: str = "end",
) -> pl.DataFrame:
    rn = {start_col: "_start", end_col: "_end"}
    rn_back = {"_start": start_col, "_end": end_col}
    if not group:
        arr = df.sort(start_col).rename(rn).to_numpy(structured=True)
        dropped = _drop_overlaps(arr)
        return pl.DataFrame(dropped).rename(rn_back)
    result = []
    for g, g_df in df.sort(group, start_col).group_by(group):
        res = _drop_overlaps(g_df.drop(group).rename(rn).to_numpy(structured=True))
        result.append(
            pl.DataFrame(res).with_columns(pl.lit(g[0]).alias(group)).rename(rn_back)
        )
    return pl.concat(result) if result else pl.DataFrame()


def spacings_cv_ci(
    N: int, L: int, seed: int | None = None, n_sample: int = 100, level: float = 0.975
) -> tuple[float, float]:
    """
    For spacing data, compute the confidence interval
    for the coefficient of variation [1]

    References
    ----------
    [1] https://doi.org/10.1016/j.jsg.2023.104830

    """
    rng = np.random.default_rng(seed)
    samples = rng.integers(1, L, (n_sample, N))
    diffs = np.diff(np.sort(samples, axis=1), axis=1)
    cv = diffs.std(axis=1) / diffs.mean(axis=1)
    std = cv.std()
    mu = cv.mean()
    return stats.norm.ppf(1 - level, loc=mu, scale=std), stats.norm.ppf(
        level, loc=mu, scale=std
    )


@jit(nopython=True)
def _get_distances(intervals):  # int64 array of shape (m, 2), rows are (start, width)
    m = intervals.shape[0]
    n = m * (m - 1) // 2
    distances = np.empty(n, dtype=np.int64)
    k = 0
    for i in range(m):
        for j in range(i + 1, m):
            if intervals[i, 0] <= intervals[j, 0]:
                first, sec = i, j
            else:
                first, sec = j, i
            distances[k] = intervals[sec, 0] - intervals[first, 0] - intervals[first, 1]
            k += 1
    return distances


@jit(nopython=True)
def _corr_sum(scales, distances):
    result = np.empty(len(scales), dtype=np.int64)
    for i, scale in enumerate(scales):
        count = (distances < scale).sum()
        result[i] = count
    return result


def spatial_correlation(
    df: pl.DataFrame,
    L: int,
    length_scales: np.ndarray,
    start_col: str = "start",
    end_col: str = "end",
    width_range: tuple[int, int] | None = None,
    weighted: bool = False,
    drop_overlapping: bool = False,
    min_motifs: int = 10,
) -> pl.DataFrame:
    """
    Compute the normalized correlation sum and count [1]
    The latter (NCC) is also known as the spatial correlation

    Parameters
    ----------
    drop_overlapping : bool
        Whether to drop overlapping events before computing NCC
        Recommended if overlapping events don't make sense

    Returns
    -------
    DataFrame of CS, CC, NCS, NCC, and their expected values at each
    length scale.

    References
    ----------
    [1] https://doi.org/10.1016/j.jsg.2017.06.012
    """
    df = (
        df.with_columns(width=pl.col(end_col) - pl.col(start_col))
        .select(start_col, "width", end_col)
        .sort(start_col)
    )
    logger.info(f"Original height {df.height}")
    if width_range:
        df = df.filter(pl.col("width").is_between(width_range[0], width_range[1]))
        logger.info(f"Height after width filtering {df.height}")
    if drop_overlapping:
        df = drop_overlaps(df, group=None, start_col=start_col, end_col=end_col)
        logger.info(f"Height after dropping overlaps {df.height}")
    if df.is_empty():
        print("WARNING: DataFrame empty after dropping overlaps")
        return pl.DataFrame()
    n = df.height
    if n <= min_motifs:
        print("WARNING: not enough motifs")
        return pl.DataFrame()
    df = df.drop(end_col)
    distances = _get_distances(df.to_numpy())
    corr_sum = _corr_sum(length_scales, distances) * (2 / (n * (n - 1)))
    corr_sum_rand = (length_scales / L) * (2 - (length_scales / L))
    corr_sum_norm = corr_sum / corr_sum_rand
    corr_count = np.diff(corr_sum)
    corr_count_rand = (np.diff(length_scales) / L) * (
        2 - (np.cumsum(length_scales)[1:] / L)
    )
    corr_count_norm = corr_count / corr_count_rand
    return pl.DataFrame(
        {
            "scale": length_scales,
            "cs": corr_sum,
            "cs_rand": corr_sum_rand,
            "ncs": corr_sum_norm,
            "cc": np.insert(corr_count, 0, np.nan),
            "cc_rand": np.insert(corr_count_rand, 0, np.nan),
            "ncc": np.insert(corr_count_norm, 0, np.nan),
        }
    ).with_row_index()


def spacings_cv(
    df: pl.DataFrame,
    start_col: str = "start",
    end_col: str = "stop",
    length_col: str = "length",
    grouping_col: str = "",
    width_range: tuple[int, int] = (90, 100),
    seed: int | None = None,
    n_sample: int = 100,
    level: float = 0.975,
) -> pl.DataFrame:
    """
    Compute the Coefficient of Variation for a set of 1D spatial
    events.
    The spacing between consecutive events A, B
    is taken to be the width between
    the stop of A, and the start of B

    Parameters
    ----------
    level : float
        Confidence level at which to compute the confidence interval
    """
    if not grouping_col:
        df = df.with_columns(group=pl.lit(1))
        grouping_col = "group"
        had_groups: bool = False
    else:
        had_groups = True
    if (
        df.group_by(grouping_col)
        .agg(pl.col(length_col))
        .with_columns(pl.col(length_col).list.n_unique())[length_col]
        > 1
    ).any():
        raise ValueError("Each group should have the same lengths")
    df = df.select(start_col, end_col, length_col, grouping_col)
    end_spacings = (
        df.select(grouping_col, length_col)
        .unique()
        .with_columns(pl.lit(1).alias(start_col))
        .rename({length_col: end_col})
    )
    df = (
        pl.concat([df, end_spacings], how="diagonal_relaxed")
        .filter(
            (pl.col(end_col) - pl.col(start_col)).is_between(
                width_range[0], width_range[1]
            )
        )
        .pipe(drop_overlaps, grouping_col, start_col, end_col)
        .unique([grouping_col, start_col])
        .with_columns(
            pl.col(start_col).rank(method="ordinal").over(grouping_col).alias("rank"),
            pl.len().over(grouping_col).alias("N"),
            (pl.col(length_col) / pl.len()).over(grouping_col).alias("mu"),
        )
        .sort(grouping_col, "rank")
        .with_columns(
            (pl.col(start_col).shift(-1) - pl.col(end_col))
            .over(grouping_col)
            .alias("space")
        )
        .group_by(grouping_col)
        .agg(
            (((pl.col("space") - pl.col("mu")).pow(2) / (pl.col("N") - 1)).sum())
            .pow(1 / 2)
            .alias("sigma"),
            pl.col("mu").first(),
            pl.col("N").first(),
            pl.col("length").first(),
        )
        .with_columns(cv=pl.col("sigma") / pl.col("mu"))
    )
    cis = [
        spacings_cv_ci(row["N"], row[length_col], seed, n_sample=n_sample, level=level)
        for row in df.iter_rows(named=True)
    ]
    ci_df = pl.DataFrame(np.array(cis), schema=["left_ci", "right_ci"])
    df = pl.concat([df, ci_df], how="horizontal").with_columns(
        significant=(pl.col("cv") > pl.col("right_ci"))
        | (pl.col("cv") < pl.col("left_ci"))
    )
    if not had_groups:
        df = df.drop(grouping_col)
    return df


def motif_similarities(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    summaries = defaultdict(list)

    count_mat = (
        df.select("motif_id", "sequence_name")
        .with_columns(pl.lit(1).alias("count"))
        .pivot("motif_id", values="count", aggregate_function="sum")
    )
    gen_seqs = count_mat.filter(~pl.col("sequence_name").str.ends_with("-TRIMMED"))
    if gen_seqs.is_empty():
        print("WARNING: generated sequences have no motifs")
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame()
    bc_dist_self = spd.pdist(gen_seqs.drop("sequence_name"), "braycurtis")
    orig = count_mat.filter(pl.col("sequence_name").str.ends_with("-TRIMMED"))
    assert (
        orig.height == 0 or orig.height == 1
    ), "There should only be one non-generated sequence in the set"
    if orig.height == 1:
        orig_vec = orig.drop("sequence_name")
        count_mat = count_mat.filter(~pl.col("sequence_name").str.ends_with("-TRIMMED"))
    else:
        orig_vec = np.array([0] * count_mat.shape[1])
    bc_dist_to_orig = spd.cdist(count_mat.drop("sequence_name"), orig_vec, "braycurtis")
    for metric, fn in zip(
        ("mean", "median", "std", "range"),
        (
            lambda x: np.mean(x),
            lambda x: np.median(x),
            lambda x: np.std(x),
            lambda x: np.max(x) - np.min(x),
        ),
    ):
        summaries["metric"].extend([metric] * 2)
        summaries["distance_category"].extend(["to_self", "to_prompt"])
        summaries["value"].append(fn(bc_dist_self))
        summaries["value"].append(fn(bc_dist_to_orig))
    distribution_self = pl.DataFrame({"value": bc_dist_self.flatten()})
    distribution_ref_comparison = pl.DataFrame(
        {"value": bc_dist_to_orig[:, 0], "sequence_name": count_mat["sequence_name"]}
    )
    return (pl.DataFrame(summaries), distribution_self, distribution_ref_comparison)


def motif_spacings(
    df: pl.DataFrame,
    length: int,
    width_range: tuple[int, int] = (90, 100),
    length_scales: np.ndarray | None = None,
    allowed_motifs: set[str] | None = None,
    seed: int | None = None,
    n_sample: int = 100,
    level: float = 0.975,
    min_motifs: int = 10,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if allowed_motifs:
        df = df.filter(
            pl.col("motif_id").is_in(allowed_motifs)
            | pl.col("motif_alt_id").is_in(allowed_motifs)
        )
    length_scales = (
        np.linspace(1, length, num=100, dtype=int)
        if length_scales is None
        else length_scales
    )
    cv_results = spacings_cv(
        df.with_columns(pl.lit(length).alias("length")),
        start_col="start",
        end_col="stop",
        grouping_col="sequence_name",
        length_col="length",
        level=level,
        n_sample=n_sample,
        width_range=width_range,
        seed=seed,
    )
    spatial_tmp = []
    for g, g_df in df.group_by("sequence_name"):
        if g_df.height < min_motifs:
            continue
        corr = spatial_correlation(
            g_df,
            L=length,
            length_scales=length_scales,
            start_col="start",
            end_col="stop",
            width_range=width_range,
            min_motifs=min_motifs,
        ).with_columns(pl.lit(g[0]).alias("sequence_name"))
        if corr.is_empty():
            corr = pl.DataFrame({"sequence_name": g[0], "lacks_motifs": True})
        else:
            corr = corr.with_columns(pl.lit(False).alias("lacks_motifs"))
        spatial_tmp.append(corr)

    if spatial_tmp:
        spatial_corr = pl.concat(spatial_tmp, how="diagonal_relaxed")
    else:
        spatial_corr = pl.DataFrame()
    return cv_results, spatial_corr


def main():
    params = snakemake.params
    df = pl.read_csv(snakemake.input[0], separator="\t", infer_schema_length=None)
    summary, d_self, to_prompt = motif_similarities(df)

    if params["scale_type"] == "logarithmic":
        scales = np.logspace(
            start=1, num=params["n_scales"], stop=params["length"], dtype=int
        )
    elif params["scale_type"] == "linear":
        scales = np.linspace(
            start=1, num=params["n_scales"], stop=params["length"], dtype=int
        )
    else:
        raise ValueError("Scale type must be `logarithmic` or `linear`")
    if (scales < 0).any():
        raise ValueError(
            "Negative scale values detected, number of scales and type may be incompatible"
        )

    cv, spatial_corr = motif_spacings(
        df,
        length_scales=scales,
        width_range=params["width_range"],
        length=params["length"],
        allowed_motifs=params["allowed_motifs"],
        n_sample=params["n_sample"],
        level=0.975,
        min_motifs=10,
    )
    summary.write_csv(snakemake.output["distance_summary"])
    d_self.write_parquet(snakemake.output["distance_self"])
    to_prompt.write_parquet(snakemake.output["distance_to_prompt"])
    cv.write_csv(snakemake.output["cv"])
    spatial_corr.write_parquet(snakemake.output["spatial_corr"])


if __name__ == "__main__":
    main()
