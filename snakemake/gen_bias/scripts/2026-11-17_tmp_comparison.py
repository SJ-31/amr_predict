#!/usr/bin/env ipython

from collections.abc import Callable, Sequence

# [2026-11-17 Tue] TODO: move this into the main script when finished
from importlib import util
from pathlib import Path

import numpy as np
import plotnine as gg
import polars as pl
import scipy.stats as stats
import yte
from Bio import SeqIO
from pyhere import here
from statsmodels.stats.multitest import multipletests

gdir = here("data", "remote", "2026-09-16_gen_bias")


def load_file_as_module(name, location):
    spec = util.spec_from_file_location(name, location)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# TODO: Structure of the output directory
# comparison_groups/between_hyperparameters/PROMPT_NAME-MODEL/DATA
# comparison_groups/between_models/PROMPT_NAME-PARAM-PARAM_VALUE/DATA
# comparison_groups/between_prompts/MODEL-/
# global_comparisons
# This is where you do big picture, or take the params from everyone


# * Sorting out the comparisons


mod = load_file_as_module("snakemake", here("snakemake", "gen_bias", "env.py"))

with open(here("snakemake", "gen_bias", "all_models.yaml")) as f:
    model_relations = mod.model_relations(yte.process_yaml(f)["models"])

hyperparam_compare = mod.create_comparison_groups(
    model_relations,
    how="between_param_values",
    outdir=gdir,
    target_output="nuc_similarity",
    prompt="e_coli_16s_no_v",
    model="evo-1-131k-base",
    param="temperature",
    check_exists=False,
)
model_compare = mod.create_comparison_groups(
    model_relations,
    how="between_models",
    outdir=gdir,
    target_output="nuc_similarity",
    prompt="e_coli_16s_no_v",
    param="temperature",
    param_value="0.4",
    check_exists=False,
)
prompts_compare = mod.create_comparison_groups(
    model_relations,
    how="between_prompts",
    outdir=gdir,
    target_output="nuc_similarity",
    prompts_compare=[
        "e_coli_16s_v1_v3",
        "e_coli_16s_v1_v6",
        "d_yakuba_coi_forward",
    ],
    model="evo-1-131k-base",
    param="temperature",
    param_value="0.4",
    check_exists=False,
)


# BUG: [2026-12-06 Sun] this is a stupid way actually
# There's a rich literature on producing rankings from pairwise comparisons that
# you have no idea about
# After you produce the rankings (which are based on distributions),
# when reporting the results you should also display the difference of the means
# or a random sample just to show readers that the rankings make sense and are significant
# Or show that they aren't...

# [2026-12-06 Sun] maybe look into other ranking methods, but for now the Copeland score
# is nice
# see https://arxiv.org/abs/1801.01253


def dominance_matrix(
    items: Sequence,
    names: Sequence,
    fn: Callable,
    multiple_testing: bool = False,
    multiple_testing_kws: dict | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    assert len(items) == len(names), "The number of items and names doesn't match"
    multiple_testing_kws = multiple_testing_kws or {}
    n = len(items)
    pairs: list[tuple[int, int]] = [
        (i, j) for i in range(n) for j in range(i, n) if i != j
    ]
    i_wins: Sequence[bool] = []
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

    return pl.DataFrame({"name": names, "wins": mat.sum(1), "losses": mat.sum(0)}), mat


# * Protein descriptors


def compare_descriptors(
    dfs: list[pl.DataFrame], names: list | None = None, threshold: float = 0.05
):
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
    tmp_novelty: dict[str, pl.DataFrame]
    tmp_gens: dict[str, pl.DataFrame]
    tmp_novelty, tmp_gens = {}, {}
    oris: dict[str, dict] = {}
    if not names:
        names = list(range(len(dfs)))
    descriptors = set()
    for df, n in zip(dfs, names):
        descriptors |= set(df.columns) - {"id"}
        orig = df.filter(pl.col("id").str.ends_with("TRIMMED"))
        assert orig.height == 1, (
            "There should only be one measure for the original prompt."
        )
        vals = orig.drop("id").row(0, named=True)
        oris[n] = vals
        df = df.with_columns(pl.lit(n).alias("name"))
        gen = df.filter(~pl.col("id").str.ends_with("TRIMMED"))
        tmp_gens[n] = gen
        tmp_novelty[n] = df.drop("id").with_columns(
            (pl.col(k) - v).abs() for k, v in vals.items()
        )
    # Testing for which value set has the greatest deviation from the prompt sequence,
    # and the probability of observing the prompt sequence in the distribution
    # of the generated sequences
    all_wins = pl.concat(
        [
            dominance_matrix(
                [df[d] for df in tmp_gens.values()],
                names=list(tmp_gens.keys()),
                fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
                multiple_testing=True,
                multiple_testing_kws={"alpha": threshold},
            )[0].with_columns(pl.lit(d).alias("descriptor"))
            for d in descriptors
        ]
    )

    test_pr_tmp = {"name": [], "p": [], "descriptor": []}
    for n, df in tmp_novelty.items():
        for desc in descriptors:
            est = stats.estimated_cdf(tmp_novelty[n][desc], oris[n][desc])
            test_pr_tmp["name"].append(n)
            test_pr_tmp["p"].append(est)
            test_pr_tmp["descriptor"].append(desc)

    novelty_long = (
        pl.concat(tmp_novelty.values())
        .unpivot(index="name")
        .cast({"value": pl.Float64, "name": str})
    )
    joined = novelty_long.join(
        all_wins.rename({"descriptor": "variable"}),
        on=["name", "variable"],
    ).join(
        pl.DataFrame(test_pr_tmp).rename({"descriptor": "variable"}),
        on=["name", "variable"],
    )
    plot = (
        gg.ggplot(joined, gg.aes(x="name", y="value", fill="wins"))
        + gg.geom_violin(position="identity", style="right")
        + gg.coord_flip()
        + gg.facet_wrap("variable", scales="free_x", nrow=2)
        + gg.theme(
            axis_ticks_minor=gg.element_blank(),
            axis_ticks_length_major=gg.element_blank(),
            figure_size=(12, 12),
        )
    )
    return novelty_long, joined, plot, all_wins


descriptor_dir = gdir / "protein_descriptors"

dfs = [
    descriptor_dir / "evo2_t1" / "gsha-raw.csv",
    descriptor_dir / "evo2_t0" / "gsha-raw.csv",
    descriptor_dir / "evo2_t2" / "gsha-raw.csv",
    descriptor_dir / "evo2_t3" / "gsha-raw.csv",
    descriptor_dir / "evo2_t4" / "gsha-raw.csv",
    descriptor_dir / "evo2_t5" / "gsha-raw.csv",
]


names = ["t1", "t0", "t2", "t3", "t4", "t5"]

long = compare_descriptors([pl.read_csv(d) for d in dfs], names)


wins, mat = dominance_matrix(
    [pl.read_csv(d)["hydrophobicity"] for d in dfs],
    names=names,
    fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
    multiple_testing=True,
)


# color with p-value, and rank by statistical significance


# * Sequence similarities

s_within = gdir / "nuc_similarity" / "evo2_t0" / "d_yakuba_coi_amplified-self.csv"
seqs = gdir / "generated" / "evo2_t0" / "d_yakuba_coi_amplified.fasta"
s_to_prompt = (
    gdir / "nuc_similarity" / "evo2_t0" / "d_yakuba_coi_amplified-to_prompt.csv"
)
within = pl.read_csv(s_within, n_rows=10_000)


def compare_seq_similarity(
    comp_dist_self: dict[str, pl.DataFrame],
    sim_self: dict[str, pl.DataFrame],
    comp_dist_to_prompt: dict[str, pl.DataFrame],
    sim_to_prompt: dict[str, pl.DataFrame],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # Which generation group is the most novel?
    wins_novelty, _ = dominance_matrix(
        [
            df["n_matches"] / df.select("length1", "length2").min_horizontal()
            for df in sim_to_prompt.values()
        ],
        names=list(sim_to_prompt.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="less").pvalue,
    )

    # Which generation group has sequences that are the most similar to each other?
    wins_consistency, _ = dominance_matrix(
        [
            df["n_matches"] / df.select("length1", "length2").min_horizontal()
            for df in sim_self.values()
        ],
        names=list(sim_self.keys()),
        fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
    )

    joined = {
        k: pl.concat(
            [
                sim_self[k].join(comp_dist_self[k], on=["query", "id"], suffix="_comp"),
                sim_to_prompt[k].join(
                    comp_dist_to_prompt[k], on=["query", "id"], suffix="_comp"
                ),
            ]
        )
        for k in sim_self.keys()
    }
    wins = pl.concat(
        [
            wins_novelty.with_columns(pl.lit("novelty").alias("group")),
            wins_consistency.with_columns(pl.lit("consistency").alias("group")),
        ]
    )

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
    tmp_corr["spearman_p_adj"] = multipletests(tmp_corr["spearman_p"])
    corr = pl.DataFrame(tmp_corr)

    return wins, corr
