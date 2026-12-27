#!/usr/bin/env python3
from __future__ import annotations

try:
    from icecream import ic

    ic.configureOutput("dbg: ", includeContext=True)
except ImportError:  # Graceful fallback if IceCream isn't installed.
    print("WARNING: icecream imported, but not installed")
    ic = lambda *a: None if not a else (a[0] if len(a) == 1 else a)  # noqa

from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import reduce
from importlib import util
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import h5py
import numpy as np
import polars as pl
import polars.selectors as cs
import scipy.stats as stats
from attrs import define
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

if TYPE_CHECKING:
    from snakemake.iocontainers import snakemake

try:
    import env
except ImportError:
    from pyhere import here

    def load_file_as_module(name, location):
        spec = util.spec_from_file_location(name, location)
        if spec and spec.loader:
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        raise ValueError("Module not found")

    env = load_file_as_module("snakemake", here("snakemake", "gen_bias", "env.py"))

"""
[2026-12-11 Fri] Notes 
- `deviation` is shorthand for the difference between measures on the
generated sequences and that of the original prompt sequence

- NOTE: Naming conventions
    - `variable` refers to the metrics of interest e.g. protein descriptors,
        motif scores, distances to neighbors etc.
    - `name` refers the name of a prompt generation group being compared
      e.g. different hyperparam values, model names if models are compared etc.
    TODO: [2026-12-26 Sat] make all of this consistent with everything
    below
"""


@define
class PCAResult:
    x: np.ndarray
    meta: pl.DataFrame
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    components: np.ndarray
    variable_names: list

    @classmethod
    def new(cls, pca: PCA, x: pl.DataFrame, *cols_drop) -> PCAResult:
        dropped = x.drop(cols_drop)
        fitted = pca.fit_transform(dropped.to_numpy())
        return cls(
            x=fitted,
            meta=x.select(cols_drop),
            variable_names=dropped.columns,
            explained_variance=pca.explained_variance_,
            explained_variance_ratio=pca.explained_variance_ratio_,
            components=pca.components_,
        )

    def save(self, filename: Path | str):
        with h5py.File(filename, "w") as f:
            f["x"] = self.x
            for col in self.meta.columns:
                f[f"meta/{col}"] = self.meta[col].to_list()
            f["explained_variance"] = self.explained_variance
            f["explained_variance_ratio"] = self.explained_variance_ratio


def dominance_matrix(
    items: Sequence,
    names: Sequence,
    fn: Callable,
    multiple_testing: bool = False,
    with_summary_stats: bool = False,
    custom_summaries: dict[str, Callable] | None = None,
    multiple_testing_kws: dict | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    assert len(items) == len(names), "The number of items and names doesn't match"
    multiple_testing_kws = multiple_testing_kws or {}
    n = len(items)
    pairs: list[tuple[int, int]] = [
        (i, j) for i in range(n) for j in range(i, n) if i != j
    ]
    i_wins: list[bool] = []
    pair_names = []
    for i, j in pairs:
        i_wins.append(fn(items[i], items[j]))
        pair_names.append((names[i], names[j]))
    if multiple_testing:
        (
            i_wins,
            p_vals,
            _,
            _,
        ) = multipletests(i_wins, **multiple_testing_kws)
    mat = np.zeros((n, n), dtype=int)
    for index, (i, j) in enumerate(pairs):
        mat[i, j] = i_wins[index]

    result = pl.DataFrame({"name": names, "wins": mat.sum(1), "losses": mat.sum(0)})
    stats_tmp = defaultdict(list)
    if with_summary_stats or custom_summaries:
        for name, item in zip(names, items):
            stats_tmp["name"].append(name)
            if with_summary_stats:
                stats_tmp["mean"].append(np.mean(item))
                stats_tmp["median"].append(np.median(item))
                stats_tmp["range"].append((np.min(item), np.max(item)))
            if custom_summaries:
                for k, summary_fn in custom_summaries.items():
                    stats_tmp[k].append(summary_fn(item))
        result = result.join(pl.DataFrame(stats_tmp), on="name")
    return result, mat


def compare_descriptors(dfs: dict[str, pl.DataFrame], threshold: float = 0.05):
    """Compare protein descriptor values within a results set

    Parameters
    ----------
    dfs : list[pl.DataFrame]
        Dataframes containing the raw descriptor values
    names : list
        Annotation for each descriptor set e.g. hyperparameter values for comparing
        the effect of hyperparameters, model names for comparing between different models

    Returns
    -------
    A tuple of two plot objects
    - Density plot showing the distribution of generated values with the value of the prompt
      sequence subtracted. For depicting "novelty"
    - Box plots showing the distribution of generated values. For depicting consistency
      of the generated sequences with respect to each measure
    """
    tmp_deviation: dict[str, pl.DataFrame]
    tmp_gens: dict[str, pl.DataFrame]
    tmp_deviation, tmp_gens = {}, {}
    oris: dict[str, dict] = {}
    descriptors = set()
    for n, df in dfs.items():
        descriptors |= set(df.columns) - {"id", "name"}
        orig = df.filter(pl.col("id").str.ends_with("TRIMMED"))
        assert orig.height == 1, (
            "There should only be one measure for the original prompt."
        )
        vals = orig.drop("id", "name").row(0, named=True)
        oris[n] = vals
        gen = df.filter(~pl.col("id").str.ends_with("TRIMMED"))
        tmp_gens[n] = gen
        tmp_deviation[n] = df.drop("id").with_columns(
            (pl.col(k) - v).abs().alias(k) for k, v in vals.items()
        )
    # Testing for which value set has the greatest deviation from the prompt sequence,
    # and the probability of observing the prompt sequence in the distribution
    # of the generated sequences
    all_wins = pl.concat(
        [
            dominance_matrix(
                [df[d].to_numpy() for df in tmp_deviation.values()],
                names=list(tmp_deviation.keys()),
                fn=lambda x, y: stats.ks_2samp(x, y, alternative="less").pvalue,
                multiple_testing=True,
                multiple_testing_kws={"alpha": threshold},
                with_summary_stats=True,
            )[0].with_columns(
                pl.lit(f"descriptor_deviation_{d}").alias("variable"),
                pl.lit(d).alias("variable_join"),
            )
            for d in descriptors
        ]
    )

    test_pr_tmp = {"name": [], "p": [], "variable": []}
    for n, df in tmp_gens.items():
        for desc in descriptors:
            est = stats.estimated_cdf(df[desc], oris[n][desc])
            test_pr_tmp["name"].append(n)
            test_pr_tmp["p"].append(est)
            test_pr_tmp["variable"].append(desc)

    deviation_long = (
        pl.concat(tmp_deviation.values())
        .unpivot(index="name")
        .cast({"value": pl.Float64, "name": str})
    )
    joined = deviation_long.join(
        all_wins.drop("variable").rename({"variable_join": "variable"}),
        on=["name", "variable"],
    ).join(
        pl.DataFrame(test_pr_tmp),
        on=["name", "variable"],
    )
    return joined, all_wins.drop("variable_join")


def compare_seq_similarity(
    comp_dist_self: dict[str, pl.DataFrame],
    sim_self: dict[str, pl.DataFrame],
    comp_dist_to_prompt: dict[str, pl.DataFrame],
    sim_to_prompt: dict[str, pl.DataFrame],
    threshold: float,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    # Which generation group is the most novel (greatest deviation from prompt)?
    dm_kws = {
        "multiple_testing": True,
        "multiple_testing_kws": {"alpha": threshold},
    }
    wins_deviation, _ = dominance_matrix(
        [
            (
                df["n_matches"] / df.select("length1", "length2").min_horizontal()
            ).to_numpy()
            for df in sim_to_prompt.values()
        ],
        names=list(sim_to_prompt.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="less").pvalue,
        with_summary_stats=True,
        **dm_kws,
    )

    # Which generation group has sequences that are the most similar to each other?
    wins_consistency, _ = dominance_matrix(
        [
            (
                df["n_matches"] / df.select("length1", "length2").min_horizontal()
            ).to_numpy()
            for df in sim_self.values()
        ],
        names=list(sim_self.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
        with_summary_stats=True,
        **dm_kws,
    )

    joined = {
        k: pl.concat(
            [
                sim_self[k]
                .join(comp_dist_self[k], on=["query", "id"], suffix="_comp")
                .drop("name_comp"),
                sim_to_prompt[k]
                .join(comp_dist_to_prompt[k], on=["query", "id"], suffix="_comp")
                .drop("name_comp"),
            ],
            how="diagonal_relaxed",
        )
        for k in sim_self.keys()
    }
    wins = pl.concat(
        [
            wins_deviation.with_columns(
                pl.lit("nucleotide_sequence_deviation").alias("variable")
            ),
            wins_consistency.with_columns(
                pl.lit("nucleotide_sequence_consistency").alias("variable")
            ),
        ]
    )

    # Correlation between sequence composition and sequence similarity
    # Expect this to be negatively correlated: as distance in base composition decreases,
    # sequence similarity should increase
    tmp_corr = {"name": [], "spearman": [], "spearman_p": []}
    for k, v in joined.items():
        lengths = v.select("length1", "length2").min_horizontal()
        spearman = stats.spearmanrho(
            v["distance"],
            v["n_matches"] / lengths,
        )
        tmp_corr["name"].append(k)
        tmp_corr["spearman"].append(spearman.statistic)
        tmp_corr["spearman_p"].append(spearman.pvalue)
    mtests = multipletests(tmp_corr["spearman_p"])
    tmp_corr["spearman_p_adj"] = mtests[1]
    corr = pl.DataFrame(tmp_corr)

    long = pl.concat(
        [
            pl.concat(sim_to_prompt.values())
            .with_columns(
                pl.lit("similarity_to_prompt").alias("variable"),
                (pl.col("n_matches") / pl.min_horizontal("length1", "length2")).alias(
                    "percent_similarity"
                ),
            )
            .select("id", "percent_similarity", "variable", "name"),
            pl.concat(sim_self.values())
            .with_columns(
                pl.lit("similarity_to_self").alias("variable"),
                (pl.col("n_matches") / pl.min_horizontal("length1", "length2")).alias(
                    "percent_similarity"
                ),
            )
            .select("id", "percent_similarity", "variable", "name"),
        ]
    )
    return wins, corr, long


def compare_motifs(
    motif_dist_self: dict[str, pl.DataFrame],
    motif_dist_to_prompt: dict[str, pl.DataFrame],
    cv: dict[str, pl.DataFrame],
    spatial_corr: dict[str, pl.DataFrame],
    threshold: float,
):
    # Which group has the greatest deviation in motif composition,
    # measured with Bray-Curtis similarity?
    dm_kws = {
        "multiple_testing": True,
        "multiple_testing_kws": {"alpha": threshold},
    }
    wins_deviation, _ = dominance_matrix(
        [df["value"].to_numpy() for df in motif_dist_to_prompt.values()],
        names=list(motif_dist_to_prompt.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="less").pvalue,
        **dm_kws,
    )
    # Which group tends to produce sequences that are more similar to each other by
    # composition?
    wins_consistency, _ = dominance_matrix(
        [df["value"].to_numpy() for df in motif_dist_self.values()],
        names=list(motif_dist_self.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
        **dm_kws,
    )
    cv_all = pl.concat(cv.values()).rename(
        {"significant": "cv_significant", "N": "n_motifs", "sequence_name": "id"}
    )

    ncc_wider = (
        pl.concat(spatial_corr.values(), how="diagonal_relaxed")
        .pivot(index=["sequence_name", "name"], values="ncc", on="index")
        .unique("sequence_name")
        .rename({"sequence_name": "id"})
        .drop("0")
        .join(
            cv_all.select(["id", "name", "cv_significant", "n_motifs"]),
            how="left",
            on=["id", "name"],
        )
        .fill_null(0)
        .fill_nan(0)
    )
    pca = PCA()
    res = PCAResult.new(
        pca,
        ncc_wider.drop("null", "cv_significant", "n_motifs"),
        "id",
        "name",
    )
    wins = pl.concat(
        [
            wins_consistency.with_columns(
                pl.lit("motif_composition_similarity").alias("variable")
            ),
            wins_deviation.with_columns(
                pl.lit("motif_composition_deviation").alias("variable")
            ),
        ]
    )
    return (
        wins,
        res,
        ncc_wider.join(
            cv_all.drop("sigma", "mu", "left_ci", "right_ci"),
            on=["id", "name"],
        ),
    )


def compare_evo_dist(
    nearest: dict[str, pl.DataFrame],
    edpl: dict[str, pl.DataFrame],
    assignment: dict[str, pl.DataFrame],
    k2_scores: dict[str, pl.DataFrame],
    threshold: float,
):
    k2_scores = {
        k: v.with_columns(
            score_novel=pl.col("score_pred") - pl.col("score_true_matching_pred_rank")
        )
        for k, v in k2_scores.items()
    }
    spec: list[tuple[Literal["less", "greater"], str, dict[str, pl.DataFrame]]] = [
        # Which group produces the most novel sequences by placement?
        # i.e. the sequences that are most distinct from known biological seqs
        ("less", "dist_nearest", nearest),
        # Which group produces the most distinct sequences from the true taxon by placement?
        ("less", "dist_prompt", nearest),
        # Which of the prompt groups has the most "certain" placements?
        ("greater", "EDPL", edpl),
        # Which group produces the most specific taxonomic assignments with k2?
        # The group that is the least is the most uncertain
        ("less", "score_pred", k2_scores),
        # Which group produces sequences that are most similar to the true taxon with k2?
        ("less", "score_true", k2_scores),
        # Which group produces sequences that are most novel with k2?
        ("greater", "entropy", k2_scores),
        # Which group's taxonomic assignments are most certain with k2?
        ("less", "score_novel", k2_scores),
        # Which group produces the most specific taxonomic assignments with placement?
        ("less", "LWR", assignment),
    ]
    # TODO: [2026-12-25 Fri] see if you can organize the others this way
    # and also merge the dfs into one
    all_wins = []
    for alt, col, df_dict in spec:
        wins, _ = dominance_matrix(
            [df[col].to_numpy() for df in df_dict.values()],
            names=list(df_dict.keys()),
            fn=lambda x, y: stats.ks_2samp(x, y, alternative=alt).pvalue,
            with_summary_stats=True,
            multiple_testing=True,
            multiple_testing_kws={"threshold": threshold},
        )
        all_wins.append(wins.with_columns(pl.lit(col).alias("variable")))
    long = pl.concat(all_wins)
    # TODO: return the pivoted distributions too
    return long


def as_frame(
    d: dict[str, Path], group_col: str = "name", **kws
) -> dict[str, pl.DataFrame]:
    check_p = next(iter(d.values()))
    result = {}
    for k, v in d.items():
        if check_p.suffix == ".json":
            fn: Callable[[Any], pl.DataFrame] = pl.read_json
        elif check_p.suffix == ".csv":
            fn = pl.read_csv
        elif check_p.suffix == ".parquet":
            fn = pl.read_parquet
        elif check_p.suffix == ".tsv":
            fn = pl.read_csv
            kws["separator"] = "\t"
        else:
            raise ValueError("Extension not recognized!")
        result[k] = fn(v, **kws).with_columns(pl.lit(k).alias(group_col))
    return result


def main():
    PARAMS: dict = snakemake.params

    if snakemake.rule == "compare_between_models":
        how = "between_models"
        kws: dict = {
            "param": PARAMS["param"],
            "prompt": PARAMS["prompt"],
            "param_value": PARAMS["param_val"],
        }
    elif snakemake.rule == "compare_between_prompts":
        how = "between_prompts"
        kws = {
            "to_compare": PARAMS["to_compare"],
            "group_name": PARAMS["prompt"],
            "param": PARAMS["param"],
            "model": PARAMS["model"],
            "param_value": PARAMS["param_val"],
        }
    else:
        how = "between_param_values"
        kws = {
            "param": PARAMS["param"],
            "prompt": PARAMS["prompt"],
            "model": PARAMS["model"],
        }

    outdir = PARAMS["outdir"]
    p_threshold = float(PARAMS["threshold"])
    relations = env.model_relations(PARAMS["model_dict"])
    kws = kws | {
        "relations": relations,
        "outdir": outdir,
        "how": how,
        "check_exists": True,
    }

    descriptors = env.create_comparison_groups(
        target_output="protein_descriptors", suffix="-raw", **kws
    )
    descriptor_deviation, descriptor_wins = compare_descriptors(
        as_frame(descriptors),
        threshold=p_threshold,
    )

    composition_self = env.create_comparison_groups(
        target_output="nuc_composition", suffix="-self", ext="parquet", **kws
    )
    composition_prompt = env.create_comparison_groups(
        target_output="nuc_composition", suffix="-to_prompt", ext="parquet", **kws
    )
    sim_self = env.create_comparison_groups(
        target_output="nuc_similarity", suffix="-self", **kws
    )
    sim_prompt = env.create_comparison_groups(
        target_output="nuc_similarity", suffix="-to_prompt", **kws
    )
    nuc_sequence_deviation_wins, nuc_sequence_corr = compare_seq_similarity(
        as_frame(composition_self),
        as_frame(sim_self),
        as_frame(composition_prompt),
        as_frame(sim_prompt),
        threshold=p_threshold,
    )

    motif_dist_self = env.create_comparison_groups(
        target_output="motifs_distances", suffix="-self", ext="parquet", **kws
    )
    cv = env.create_comparison_groups(
        target_output="motifs_spatial_distribution", suffix="-cv", **kws
    )
    spatial_corr = env.create_comparison_groups(
        target_output="motifs_spatial_distribution",
        suffix="-spatial_correlation",
        ext="parquet",
        **kws,
    )
    motif_dist_prompt = env.create_comparison_groups(
        target_output="motifs_distances", suffix="-to_prompt", ext="parquet", **kws
    )
    motif_wins, ncc_pca, spatial_metrics_joined = compare_motifs(
        motif_dist_self=as_frame(motif_dist_self),
        motif_dist_to_prompt=as_frame(motif_dist_prompt),
        cv=as_frame(cv),
        spatial_corr=as_frame(spatial_corr),
        threshold=p_threshold,
    )

    all_wins = pl.concat(
        [
            descriptor_wins,
            motif_sim_wins,
            motif_deviation_wins,
            nuc_sequence_deviation_wins,
        ],
        how="diagonal_relaxed",
    )

    nuc_sequence_corr.write_parquet(snakemake.output["sim_comp_corr"])
    all_wins.write_csv(snakemake.output["wins"])
    spatial_metrics_joined.write_parquet(snakemake.output["spatial_metrics"])
    ncc_pca.save(snakemake.output["spatial_corr_pca"])


def global_pca():
    from sklearn.preprocessing import StandardScaler

    outputs: dict[str, list[Path]] = snakemake.params["outputs"]
    models: dict = snakemake.params["model_dict"]
    join_cols = ["sequence_name", "prompt", "model"]

    def get_spatial_deviation(
        df: pl.DataFrame, which: Literal["cv", "spatial_corr"]
    ) -> pl.LazyFrame:
        if which == "cv":
            df = df.select("cv", *join_cols)
            prompt_cv = df.filter(pl.col("sequence_name").str.ends_with("-TRIMMED"))[
                "cv"
            ][0]
            df = df.filter(
                ~pl.col("sequence_name").str.ends_with("-TRIMMED")
            ).with_columns(cv=pl.col("cv") - prompt_cv)
        else:
            df = (
                df.select("ncc", "index", *join_cols)
                .pivot(index=join_cols, values="ncc", on="index")
                .drop("0")
            )
            no_prompt = df.filter(~pl.col("sequence_name").str.ends_with("-TRIMMED"))
            dist = cdist(
                no_prompt.drop("sequence_name").to_numpy(),
                df.filter(pl.col("sequence_name").str.ends_with("-TRIMMED"))
                .drop("sequence_name")
                .to_numpy(),
            )
            df = pl.DataFrame(
                {
                    "sequence_name": no_prompt["sequence_name"],
                    "ncc_dist": dist[:, 0],
                }
            ).join(df.select(join_cols), on="sequence_name")
        return df.lazy()

    def get_annotate_df(path: Path) -> pl.LazyFrame:
        if path.suffix == ".parquet":
            df = pl.scan_parquet(path)
        else:
            df = pl.scan_csv(path)

        m: dict = models[path.parent.stem]
        df = df.with_columns(
            pl.lit(path.stem).alias("prompt").str.replace("-.*", ""),
            pl.lit(m["kws"]["model_name"]).alias("model"),
            pl.lit(m["kws"].get("temperature", None)).alias("temperature"),
        )
        return df

    all_seq_deviation = pl.concat(
        [
            get_annotate_df(o)
            .rename({"id": "sequence_name"})
            .with_columns(
                sim_percent=pl.col("n_matches")
                / pl.min_horizontal(["length1", "length2"])
            )
            .select("sim_percent", *join_cols)
            for o in outputs["nuc_similarity"]
            if o.stem.endswith("-to_prompt")
        ]
    )
    all_motif_deviation = pl.concat(
        [
            get_annotate_df(o).rename({"value": "motif_bc_sim"})
            for o in outputs["motif_distances"]
            if o.stem.endswith("-to_prompt")
        ]
    )
    all_cv_deviation = pl.concat(
        [
            get_spatial_deviation(get_annotate_df(o).collect(), "cv")
            for o in outputs["motifs_spatial_distribution"]
            if o.stem.endswith("-cv")
        ]
    )
    all_ncc_deviation = pl.concat(
        [
            get_spatial_deviation(get_annotate_df(o).collect(), "spatial_corr")
            for o in outputs["motifs_spatial_distribution"]
            if o.stem.endswith("-spatial_correlation")
        ]
    )
    together = reduce(
        lambda x, y: x.join(y, how="outer", on=join_cols),
        [all_seq_deviation, all_cv_deviation, all_motif_deviation, all_ncc_deviation],
    ).collect()
    scaler = StandardScaler()
    pca = PCA()

    # TODO: [2026-12-13 Sun] also include the evolutionary distance when that's done
    # TODO: [2026-12-26 Sat] you can concat the wins into one big df
    # for plotting purposes

    together = pl.concat(
        [
            pl.DataFrame(
                scaler.fit_transform(
                    together.drop(join_cols).fill_nan(0).fill_null(0).to_numpy()
                ),
                schema=together.drop(join_cols).columns,
            ),
            together,
        ],
        how="horizontal",
    )
    res = PCAResult.new(pca, together, *join_cols)
    res.save(snakemake.output[0])


if __name__ == "__main__":
    if snakemake.rule == "global_pca":
        global_pca()
    else:
        main()
