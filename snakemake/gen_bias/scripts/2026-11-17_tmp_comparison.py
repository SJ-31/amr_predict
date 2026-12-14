#!/usr/bin/env ipython

import os
import pickle
from collections.abc import Sequence

# [2026-11-17 Tue] TODO: move this into the main script when finished
from importlib import util
from pathlib import Path

import networkx as nx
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
    if spec and spec.loader:
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        raise ValueError("module could not be loaded")
    return module


# TODO: Structure of the output directory
# comparison_groups/between_hyperparameters/PROMPT_NAME-MODEL/DATA
# comparison_groups/between_models/PROMPT_NAME-PARAM-PARAM_VALUE/DATA
# comparison_groups/between_prompts/MODEL-/
# global_comparisons
# This is where you do big picture, or take the params from everyone


# * Sorting out the comparisons


mod = load_file_as_module("snakemake", here("snakemake", "gen_bias", "env.py"))
main = load_file_as_module("snakemake", here("snakemake", "gen_bias", "main.py"))
comp = load_file_as_module(
    "snakemake", here("snakemake", "gen_bias", "scripts", "comparison.py")
)
met = load_file_as_module(
    "snakemake", here("snakemake", "gen_bias", "scripts", "motif_metrics.py")
)

with open(here("snakemake", "gen_bias", "all_models.yaml")) as f:
    models = yte.process_yaml(f)["models"]
    model_relations = mod.model_relations(models)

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


# * Protein descriptors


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

long = comp.compare_descriptors([pl.read_csv(d) for d in dfs], names)


wins, mat = comp.dominance_matrix(
    [pl.read_csv(d)["hydrophobicity"] for d in dfs],
    names=names,
    fn=lambda x, y: stats.ks_2samp(x, y, alternative="greater").pvalue,
    multiple_testing=True,
)


# * Motif comparisons

from sklearn.decomposition import PCA, SparsePCA

hparam = mod.create_comparison_groups(
    model_relations,
    how="between_param_values",
    outdir=gdir,
    target_output="motifs_spatial_distribution",
    prompt="e_coli_16s_no_v",
    model="evo2_7b",
    suffix="-cv",
    ext="csv",
    param="temperature",
    check_exists=False,
)

frames = {
    k: pl.read_csv(v).with_columns(pl.lit(k).alias("group"))
    for k, v in hparam.items()
    if v.exists()
}

alf = pl.concat(frames.values(), how="diagonal_relaxed")


assigned = 7215
true_taxid = 7245

df = pl.read_csv(gdir / "taxonomy_k2/evo2_t0/d_yakuba_coi_amplified.csv")

best_hits = (
    df.unique(["id", "taxid", "kmer_direct"])
    .with_columns(
        pl.col("kmer_direct").rank("ordinal", descending=True).over("id").alias("rank")
    )
    .filter(pl.col("rank") == 1)
)

taxids = set(best_hits["taxid"].unique())

with open(Path(os.environ["XDG_CACHE_HOME"]) / "tax_digraph.pkl", "rb") as f:
    G = pickle.load(f)


def rank2lineage_ids(
    taxid: int, G: nx.DiGraph, ranks=("species", "genus", "family", "order", "class")
) -> dict:
    lin = {
        r: id
        for id in nx.ancestors(G, taxid)
        if (r := G.nodes[id].get("rank")) in ranks
    }
    lin[G.nodes[taxid]["rank"]] = taxid
    return lin
