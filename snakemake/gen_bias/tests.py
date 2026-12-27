#!/usr/bin/env ipython
try:
    from icecream import ic

    ic.configureOutput("dbg: ", includeContext=True)
except ImportError:  # Graceful fallback if IceCream isn't installed.
    ic = lambda *a: None if not a else (a[0] if len(a) == 1 else a)  # noqa
import os
import pickle
from pathlib import Path

import pytest
import yte
from pyhere import here

import scripts.comparison as scomp
from env import TARGETS, create_comparison_groups, model_relations
from main import get_common_taxid, k2_composition_score, k2_lca_entropy

REMOTE: Path = here("data", "remote")
OUTDIR: Path = REMOTE / "2026-09-16_gen_bias"

if "XDG_CACHE_HOME" not in os.environ:
    with open(here(REMOTE, "tax_digraph.pkl"), "rb") as f:
        G = pickle.load(f)
else:
    with open(Path(os.environ["XDG_CACHE_HOME"]) / "tax_digraph.pkl", "rb") as f:
        G = pickle.load(f)


def test_k2_entropy():
    import numpy as np
    from scipy import stats

    s2 = k2_lca_entropy("7215:50 7214:50", G)
    assert s2 == stats.entropy([0.5, 0.5])
    s1 = k2_lca_entropy("7215:50 7214:50 U:200 0:107", G)
    assert s1 == stats.entropy([0.5, 0.5])
    s3 = k2_lca_entropy("7215:50 7214:30 142:14", G)
    assert s3 == stats.entropy([50 / 94, 30 / 94, 14 / 94])
    assert np.isnan(k2_lca_entropy("U:100", G))


def test_comp_score():
    assert k2_composition_score("7215:100", 7215, G) == 1
    assert k2_composition_score("6040:100", 7215, G) == 0
    s2 = k2_composition_score("7215:50 7214:50", 7215, G)
    ic(s2)
    lca = "33392:13 3701063:1 33392:9 3701061:2 33392:5 3701061:2 33392:2 43738:5 325434:1 43738:5 7147:1 3701063:1 7147:5 139649:6 43738:1 139649:9 43741:5 0:12 286459:5 0:4 286459:1 0:6 286459:1 0:2 480117:5 43738:2 0:2 85512:5 33392:1 325434:5 33392:5 3701063:2 33392:2 33412:4 3701061:2 33392:1 3701061:5 3701063:2 6656:1 85512:1 33392:5 37572:3 3701028:9 286706:4 43738:1 174621:5 35570:5 174621:3 7147:6 33392:6 33412:7 3701063:1 33392:5 3701062:1 33392:1 3701062:5 33392:4 3701063:5 3701061:5 33392:3 3701028:6 30033:1 3701061:5 644619:7 43817:4 644619:1 43817:7 644619:7 0:43 7147:5 0:2 43738:5 469753:2 0:1 43786:5 3701063:1 3701061:1 0:10 7217:9 7230:3 0:11 174621:1 33392:5 3701028:1 33392:5 0:1 313075:5 33392:10 7147:5 469753:1 7147:5 3701063:3 3701028:4 7147:5 43786:2 3701063:1 0:2 3701063:1 3701062:5 33392:2 3701062:3 30033:4 3701062:11 480117:5 43738:9 35570:4 43738:5 7222:2 286459:1 0:1 35570:5 7222:1 0:1 6978:5 0:2 35570:5 0:5 35570:3 32358:5 43738:1 32358:5 0:8 32281:6 7215:8 43738:1 3701063:5 78633:2 3701063:15 35570:3 3701063:7 129554:1 3701063:1 129554:6 3701063:11 33340:3 3701063:10 7229:4 3701062:3 29031:1 3701063:3 166361:5 0:5 32358:1 0:11 32358:3 0:5 7375:1 0:5 7230:1 0:15 7222:5 0:66 7222:10 286459:4 0:4 286459:5 7147:1 7274:5 0:9 7274:5 0:4 30033:3 0:5"
    assert s2 != 1
    ic(k2_composition_score(lca, 7215, G))


def test_common_taxid():
    r, i, _ = get_common_taxid([1779491, 1845000, 955], G)
    assert (r, i) == ("genus", 953)
    r2, i2, _ = get_common_taxid([942, 9940], G, ("species", "genus", "family"))
    assert (r2, i2) == ("", 0)


@pytest.fixture
def mrelations():
    with open(here("snakemake", "gen_bias", "all_models.yaml")) as f:
        models = yte.process_yaml(f)["models"]
        mr = model_relations(models)
    return mr


@pytest.fixture
def hyperparam_compare(mrelations):
    def fn(
        target_output: TARGETS = "nuc_similarity",
        prompt="e_coli_16s_no_v",
        model="evo-1-131k-base",
        prefix="",
        ext="csv",
        suffix="",
    ):
        return create_comparison_groups(
            mrelations,
            how="between_param_values",
            outdir=OUTDIR,
            target_output=target_output,
            prompt=prompt,
            model=model,
            param="temperature",
            prefix=prefix,
            suffix=suffix,
            ext=ext,
            check_exists=False,
        )

    return fn


def test_compare_descriptors(hyperparam_compare):
    hp = hyperparam_compare("protein_descriptors", suffix="-raw")
    print(scomp.compare_descriptors(scomp.as_frame(hp)))


def test_compare_motifs(hyperparam_compare):
    motif_dist_self = hyperparam_compare(
        target_output="motifs_distances", suffix="-self", ext="parquet", prompt="gtf2h3"
    )
    cv = hyperparam_compare(
        target_output="motifs_spatial_distribution", suffix="-cv", prompt="gtf2h3"
    )
    spatial_corr = hyperparam_compare(
        target_output="motifs_spatial_distribution",
        suffix="-spatial_correlation",
        ext="parquet",
        prompt="gtf2h3",
    )
    motif_dist_prompt = hyperparam_compare(
        target_output="motifs_distances",
        suffix="-to_prompt",
        ext="parquet",
        prompt="gtf2h3",
    )
    motif_wins, ncc_pca, spatial_metrics_joined = scomp.compare_motifs(
        motif_dist_self=scomp.as_frame(motif_dist_self),
        motif_dist_to_prompt=scomp.as_frame(motif_dist_prompt),
        cv=scomp.as_frame(cv),
        spatial_corr=scomp.as_frame(spatial_corr),
        threshold=0.05,
    )
    print(motif_wins)
    print(ncc_pca)
    print(spatial_metrics_joined)


def test_compare_seq_similarity(hyperparam_compare):
    composition_self = hyperparam_compare(
        target_output="nuc_composition", suffix="-self", ext="parquet"
    )
    composition_prompt = hyperparam_compare(
        target_output="nuc_composition", suffix="-to_prompt", ext="parquet"
    )
    sim_self = hyperparam_compare(target_output="nuc_similarity", suffix="-self")
    sim_prompt = hyperparam_compare(target_output="nuc_similarity", suffix="-to_prompt")
    nuc_sequence_deviation_wins, nuc_sequence_corr, long = scomp.compare_seq_similarity(
        scomp.as_frame(composition_self),
        scomp.as_frame(sim_self),
        scomp.as_frame(composition_prompt),
        scomp.as_frame(sim_prompt),
        threshold=0.05,
    )
    print(nuc_sequence_deviation_wins)
    print(nuc_sequence_corr)
    print(long)


# TODO: make one  for compare_evo_dist
