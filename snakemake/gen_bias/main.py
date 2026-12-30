#!/usr/bin/env python3
import json
import pickle
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from scipy import stats

try:
    from icecream import ic

    ic.configureOutput("dbg: ", includeContext=True)
except ImportError:  # Graceful fallback if IceCream isn't installed.
    ic = lambda *a: None if not a else (a[0] if len(a) == 1 else a)  # noqa
import random
from types import SimpleNamespace

import networkx as nx
import numpy as np
import polars as pl
from Bio import SeqIO
from Bio.Data.CodonTable import TranslationError
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from peptides import Peptide
from scipy.spatial.distance import pdist, squareform

if TYPE_CHECKING:
    from snakemake.iocontainers import snakemake
try:
    PARAMS: dict = snakemake.params
except NameError:
    snakemake = SimpleNamespace(
        input=SimpleNamespace(),
        output=SimpleNamespace(),
        params=SimpleNamespace(),
        wildcards=SimpleNamespace(),
        config={},
        resources=SimpleNamespace(),
        threads=4,
        log="",
        bench_record=None,
        rule="",
        rules=SimpleNamespace(),
        configfiles=[],
        conda_prefix="",
    )


RCONFIG: dict = snakemake.config.get(snakemake.rule, {})
RNG: int = snakemake.config.get("rng", 20021031)
INPUT = snakemake.input
OUTPUT = snakemake.output
WC = snakemake.wildcards

random.seed(RNG)

AMBIGUOUS: dict[str, tuple] = {
    "R": ("A", "G"),
    "Y": ("C", "T"),
    "S": ("G", "C"),
    "W": ("A", "T"),
    "K": ("G", "T"),
    "M": ("A", "C"),
}


def translate(seq: SeqRecord | Seq) -> Peptide:
    for to_clean in ("_", " ", "|"):
        if isinstance(seq, SeqRecord) and seq.seq:
            seq.seq = seq.seq.replace(to_clean, "")
        elif isinstance(seq, Seq):
            seq = seq.replace(to_clean, "")
    for ambig, options in AMBIGUOUS.items():
        if isinstance(seq, SeqRecord) and seq.seq:
            seq.seq = seq.seq.replace(ambig, random.choice(options))
        elif isinstance(seq, Seq):
            seq = seq.replace(ambig, random.choice(options))
    if (remainder := len(seq) % 3) != 0:
        add = 3 - remainder
        seq = seq + ("N" * add)
    try:
        translated = seq.translate()
    except TranslationError as e:
        print(f"ERROR: Cannot translate problematic sequence {seq}")
        raise e
    return Peptide(str(translated.seq))


def rank2lineage_ids(
    taxid: int, G: nx.DiGraph, ranks=("species", "genus", "family", "order", "class")
) -> dict:
    """
    Returns
    -------
    Dictionary mapping rank names to the taxids for the lineage of `taxid`
    """
    lin = {
        r: id
        for id in nx.ancestors(G, taxid)
        if (r := G.nodes[id].get("rank")) in ranks
    }
    lin[G.nodes[taxid]["rank"]] = taxid
    return lin


def parse_k2_lca(lca: str, classified_taxid: int, G: nx.DiGraph) -> dict:
    """
    Parse kraken2's LCA string to count the number of k-mers assigned
    to the classified taxon (and its descendants), k-mers not found
    in the database, k-mers assigned to other taxa, and k-mers with
    ambiguous nucleotides

    Parameters
    ----------
    lca : str
    classified_taxid : int
    G : nx.DiGraph
        DiGraph storing ncbi taxonomy relations
    """
    lca = lca.strip()
    result: dict = {
        "kmer_ambiguous": 0,
        "kmer_unknown": 0,
        "kmer_other_taxid": 0,
        "kmer_total": 0,
        "kmer_direct": 0,
        "n_other_taxid": 0,
        "kmer_other_taxid_std": None,
        "unclassified": False,
    }
    mapping = {"A": "kmer_ambiguous", "0": "kmer_unknown"}
    if classified_taxid == 0:  # Sequence is unclassified
        descendants = []
        result["unclassified"] = True
    else:
        try:
            descendants = [str(d) for d in nx.descendants(G, classified_taxid)]
        except nx.NetworkXError:
            print(f"WARNING: node {classified_taxid} is not in the digraph")
            return result
        descendants.append(str(classified_taxid))
        mapping.update({d: "kmer_direct" for d in descendants})
    try:
        counts: pl.DataFrame = (
            pl.DataFrame(
                map(lambda x: x.split(":"), lca.split(" ")),
                schema={"taxid": str, "count": int},
            )
            .with_columns(pl.col("taxid"))
            .group_by("taxid")
            .agg(pl.col("count").sum())
        )
    except pl.exceptions.ShapeError as e:
        print(f"lca {lca}")
        raise e
    agg: dict = (
        counts.with_columns(
            pl.col("taxid")
            .replace_strict(mapping, default="kmer_other_taxid")
            .alias("category")
        )
        .group_by("category")
        .agg(pl.col("count").sum(), pl.col("count").std().alias("std"))
        .rows_by_key("category", unique=True, named=True)
    )
    result.update({k: v["count"] for k, v in agg.items()})
    result["kmer_total"] = counts["count"].sum()
    result["kmer_other_taxid_std"] = agg.get("kmer_other_taxid", {}).get("std")
    result["n_other_taxid"] = len(
        set(counts["taxid"].unique()) - set(descendants) - {"0"}
    )
    return result


def k2_lca_entropy(lca: str, G: nx.DiGraph) -> float:
    """
    Compute the entropy of k2's kmer assignments. The probability of assignment
    to each taxon is given by the proportion of its kmers in the total (assigned) kmer count
    """
    lca = lca.strip()
    assigned_kmers: dict[int, int] = {}
    kmer_total = 0
    for taxon in lca.split(" "):
        taxid, kmer_count = (int(t) if t.isdigit() else -1 for t in taxon.split(":"))
        if taxid <= 0 or not (taxid in G and G.nodes[taxid].get("rank")):
            continue
        kmer_total += kmer_count
        if taxid in G and G.nodes[taxid].get("rank"):
            assigned_kmers[taxid] = assigned_kmers.get(taxid, 0) + kmer_count
    ic(assigned_kmers)
    if not assigned_kmers:
        return np.nan
    proba = {k: v / kmer_total for k, v in assigned_kmers.items()}
    ic(proba)
    return stats.entropy(list(proba.values()))


def k2_composition_score(
    lca: str,
    ref_taxid: int,
    G: nx.DiGraph,
    ranks: tuple[str, ...] = ("species", "genus", "family", "order", "class"),
    true_lineage: dict | None = None,
) -> float:
    """
    Compute a score representing how close a kraken2 taxonomic assignment is to some
    reference taxon.

    The score ranges from 0 (worst) - 1 (best), and is 1 when all (classified)
    kmers in the LCA string are assigned to `true_taxid`

    It is 0 when there no kmers could be assigned to taxa in the lineage `true_taxid`,
        with respect to the taxonomic ranks defined in `ranks`.

    Parameters
    ----------
    ranks : tuple[str, ...]
        Ranks at which to score kmers. Must be ordered with highest specificity first.
        Include only low-level taxa (e.g. 'species', 'genus')
        for a more stringent version of the score
    """
    lca = lca.strip()
    try:
        kmer_total = sum(
            [
                int(kmer)
                if taxid.isdigit()
                and int(taxid) in G
                and G.nodes[int(taxid)].get("rank")
                else 0
                for taxid, kmer in map(lambda x: x.split(":"), lca.split(" "))
            ]
        )
    except IndexError as e:
        # DEBUG: [2026-12-26 Sat] figure out what sort of lca string this is
        print(f"WARNING: lca could not be split.\nProblematic string: {lca}")
        raise e

    if not true_lineage:
        try:
            true_lineage = rank2lineage_ids(ref_taxid, G, ranks=ranks)
        except KeyError:
            raise ValueError("`true_taxid` must be assignable to a taxonomic rank")
    ranks = tuple([r for r in ranks if r in true_lineage.keys()])

    max_score = kmer_total * len(ranks)
    score_acc, count_offset = 0, 0
    for i, rank in enumerate(ranks):
        clade_true = true_lineage[rank]
        counts = parse_k2_lca(lca, clade_true, G)
        direct = counts["kmer_direct"] - count_offset
        score_acc += (len(ranks) - i) * direct
        count_offset += direct
    try:
        return score_acc / max_score
    except ZeroDivisionError:
        return 0


def get_common_taxid(
    taxids: Sequence,
    G: nx.DiGraph,
    ranks=("species", "genus", "family", "order", "class"),
) -> tuple[str, int, dict]:
    """
    Return a tuple of
    1, 2 The most specific rank and taxid that `taxids` have in common.
    3 Dictionary containing the Gini impurities at each rank
    """
    ranks_df = pl.from_dicts(
        rank2lineage_ids(t, G, ranks)
        for t in taxids
        if t in G and G.nodes[t].get("rank")
    )
    gini = {}
    for col in ranks_df.columns:
        freqs = ranks_df.filter(pl.col(col).is_not_null())[col].value_counts(
            normalize=True
        )
        gini[col] = (freqs["proportion"] * (1 - freqs["proportion"])).sum()
    agg_ranks = (
        ranks_df.unpivot(variable_name="rank", value_name="taxid")
        .group_by("rank")
        .agg(pl.col("taxid"))
        .with_columns(
            pl.col("taxid").list.n_unique().alias("n_unique"),
            pl.col("taxid").list.first(),
        )
    )
    common = agg_ranks.filter(pl.col("n_unique") == 1)
    if common.is_empty():
        return "", 0, gini
    elif common.height > 1:
        as_dict = dict(zip(common["rank"], common["taxid"]))
        for rank in ranks:
            if rank in as_dict:
                return rank, as_dict[rank], gini
    return common["rank"][0], common["taxid"][0], gini


def get_nearest_dist(file: Path | str, prefix: str = "query_") -> pl.DataFrame:
    """
    For each generated sequence, return the distance to the nearest
    entries in `dist_df` and their identities
    """
    import polars.selectors as cs

    dist_df = pl.read_csv(file, separator="\t", skip_rows=1, has_header=False)
    dist_df.columns = ["node"] + dist_df["column_1"].to_list()

    no_queries = dist_df.filter(
        ~pl.col("node").str.starts_with(prefix)
    ).with_row_index()
    min_idx: pl.DataFrame = no_queries.select(
        cs.starts_with("query").arg_min()
    ).transpose(include_header=True, header_name="query", column_names=["index"])
    min_vals: pl.DataFrame = no_queries.select(cs.starts_with("query").min()).transpose(
        include_header=True, header_name="query", column_names=["value"]
    )
    return (
        min_idx.join(no_queries.select(["node", "index"]), on="index")
        .join(min_vals, on="query")
        .drop("index")
    )


def get_props(
    peps: list[Peptide], descriptor: str, ids: list[str] | None = None, **kws
) -> pl.DataFrame:
    if descriptor not in dir(peps[0]):
        raise ValueError(f"the given descriptor `{descriptor}` isn't valid")

    r1 = getattr(peps[0], descriptor)(**kws)
    ids = [f"p{i}" for i in range(len(peps))] if ids is None else ids
    convert = "_fields" in dir(r1)

    def fn(pep: Peptide) -> np.ndarray | list:
        res = getattr(pep, descriptor)(**kws)
        if convert:
            return np.array(res)
        return res

    tmp = [r1] + [fn(pep) for pep in peps[1:]]
    df = (
        pl.DataFrame(np.vstack(tmp), schema=r1._fields)
        if convert
        else pl.DataFrame({descriptor: tmp})
    )
    df = df.with_columns(pl.Series(ids).alias("id"))
    return df


def repetition_score(seq: str) -> dict:
    """ """
    pass


def pdist2df(
    df: pl.DataFrame, id_col: str = "id", prefix: str = "id_", **kws
) -> pl.DataFrame:
    mat = squareform(pdist(df.drop(id_col), **kws))
    names = df[id_col]
    tmp = {f"{prefix}x": [], f"{prefix}y": [], "distance": []}
    for i, j in combinations(range(len(df[id_col])), 2):
        tmp[f"{prefix}x"].append(names[i])
        tmp[f"{prefix}y"].append(names[j])
        tmp["distance"].append(mat[i, j])
    return pl.DataFrame(tmp)


def seq_composition(fasta: Path, vocab: Sequence) -> pl.DataFrame:
    dicts = [
        {v: seq.count(v) for v in vocab} | {"id": seq.id}
        for seq in SeqIO.parse(fasta, "fasta")
    ]
    return pl.from_dicts(dicts)


# * Rules


def translate_fasta() -> None:
    gen = [
        f">{seq.id}\n{translate(seq).sequence}"
        for seq in SeqIO.parse(INPUT[0], "fasta")
    ]
    with open(OUTPUT[0], "w") as f:
        f.write("\n".join(gen))


def _get_composition() -> None:
    """
    Compute sequence composition and their pairwise euclidean distances as well as
    the distance to the prompt
    """
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import Normalizer

    vocab = "ATCG" if PARAMS["molecule"] == "nuc" else "ARNDCQEGHILKMFPSTWYVXBZU"
    # Last four are non-canonical AAs

    df = pl.concat(
        [
            seq_composition(INPUT["prompt_full"], vocab),
            seq_composition(INPUT["generated"], vocab),
        ]
    )
    ids: pl.Series = df["id"]
    cols = df.drop("id").columns
    vocab_counts = df
    df = pl.DataFrame(
        Normalizer().fit_transform(df.drop("id")), schema=cols
    ).with_columns(id=ids)
    prompt_comp = df.filter(pl.col("id").str.ends_with("-TRIMMED"))
    gen_comp = df.filter(~pl.col("id").str.ends_with("-TRIMMED"))
    pairwise = pdist2df(gen_comp, id_col="id", prefix="id_").rename(
        {"id_x": "query", "id_y": "id"}
    )
    to_prompt = pl.DataFrame(
        cdist(gen_comp.drop("id"), [prompt_comp.drop("id").row(0)])
    ).with_columns(
        pl.lit(prompt_comp["id"][0]).alias("query"), gen_comp["id"].alias("id")
    )

    vocab_counts.write_csv(OUTPUT["comp"])
    pairwise.write_parquet(OUTPUT["dist_self"])
    to_prompt.write_parquet(OUTPUT["dist_to_prompt"])


def get_composition():
    _get_composition()


def get_composition_aa():
    _get_composition()


def get_repetition_score() -> None:
    pass


def describe_protein_seqs() -> None:
    """
    Compute the generated sequences' average distance from their prompt
    across several peptide descriptors
    """
    from functools import reduce

    from scipy.spatial.distance import cdist

    prompt: SeqRecord = SeqIO.read(INPUT["prompt_full"], "fasta")
    ids, peps = [prompt.id], [Peptide(str(prompt.seq))]

    for seq in SeqIO.parse(INPUT["generated"], "fasta"):
        ids.append(seq.id)
        peps.append(Peptide(str(seq.seq)))

    tmp_dist = {"descriptor": [], "value": []}
    dfs = []
    for descriptor, kws in RCONFIG.items():
        kws = kws or {}
        df = get_props(peps=peps, descriptor=descriptor, ids=ids, **kws)
        dfs.append(df)

        prompt_val: np.ndarray = np.array([df.drop("id").row(0)])
        vals: np.ndarray = df.drop("id").slice(1).to_numpy()
        tmp_dist["descriptor"].append(descriptor)
        tmp_dist["value"].append(cdist(prompt_val, vals).mean())

    mean_dist: pl.DataFrame = pl.DataFrame(tmp_dist)
    combined: pl.DataFrame = reduce(lambda x, y: x.join(y, on="id"), dfs)
    mean_dist.write_csv(OUTPUT["mean"])
    combined.write_csv(OUTPUT["vals"])


def merge_k2_hits():
    dfs = []
    with open(PARAMS["digraph"], "rb") as f:
        G: nx.DiGraph = pickle.load(f)
    for i in INPUT:
        db = Path(i).parent.stem
        df = pl.read_csv(
            i,
            separator="\t",
            schema={
                "status": pl.String,
                "id": pl.String,
                "taxid": pl.Int64,
                "length": pl.Int64,
                "lca": pl.String,
            },
        ).with_columns(pl.lit(db).alias("query_db"))
        df = df.with_columns(
            pl.Series(
                parse_k2_lca(lca, assigned, G)
                for lca, assigned in zip(df["lca"], df["taxid"])
            ).struct.unnest()
        )
        dfs.append(df)
    df = pl.concat(dfs, how="diagonal_relaxed")
    df.write_csv(OUTPUT[0])


def get_best_k2_hits():
    lca_df = pl.scan_csv(INPUT[0])
    true_taxid: int = PARAMS["true_taxid"]
    scored_ranks = PARAMS["scored_ranks"]
    with open(PARAMS["digraph"], "rb") as f:
        G: nx.DiGraph = pickle.load(f)
    tmp: dict = defaultdict(list)
    n_unique = len(lca_df.collect()["id"].unique())
    best_hits = (
        lca_df.unique(["id", "taxid", "kmer_direct"])
        .with_columns(
            pl.col("kmer_direct")
            .rank("ordinal", descending=True)
            .over("id")
            .alias("rank")
        )
        .filter(pl.col("rank") == 1)
        .collect()
    )
    true_lineage = rank2lineage_ids(true_taxid, G, scored_ranks)
    assert len(best_hits["id"].unique()) == n_unique, (
        "BUG: some sequence ids were dropped"
    )
    for row in best_hits.iter_rows(named=True):
        pred: int = row["taxid"]
        if row["unclassified"] or pred == 1:  # taxid of 1 is the root, not informative
            continue
        score_true = k2_composition_score(
            row["lca"], true_taxid, G, scored_ranks, true_lineage=true_lineage
        )
        entropy = k2_lca_entropy(row["lca"], G)
        tmp["id"].append(row["id"])
        tmp["taxid"].append(pred)
        tmp["score_true"].append(score_true)
        tmp["entropy"].append(entropy)
        pred_rank = G.nodes.get(pred, {}).get("rank")
        if not pred_rank and pred in G:
            print(
                f"WARNING: rank of taxon {pred} (attributes dict: {G.nodes[pred]}) not found"
            )
            # DEBUG: [2026-12-26 Sat] check what sort of taxon is this before dismissing it
            raise ValueError
        if pred in G and pred_rank:
            true_matching = true_lineage.get(pred_rank)
            score_pred = k2_composition_score(row["lca"], pred, G, scored_ranks)
            if not true_matching:
                print(
                    f"WARNING: rank of predicted taxon could not be matched ({pred_rank}), using family instead"
                )
                score_true_matching = 0
                true_matching = true_lineage["family"]
            if true_matching == true_taxid:
                score_true_matching = score_true
            else:
                score_true_matching = k2_composition_score(
                    row["lca"], true_matching, G, scored_ranks
                )
            tmp["score_pred"].append(score_pred)
            tmp["pred_rank"].append(pred_rank)
            tmp["score_true_matching_pred_rank"].append(score_true_matching)
        else:
            tmp["score_pred"].append(0)
            tmp["score_true_matching_pred_rank"].append(0)
            tmp["pred_rank"].append(None)

    score_df = pl.DataFrame(
        tmp,
        schema={
            "id": pl.String,
            "taxid": pl.Int64,
            "score_true": pl.Float64,
            "score_pred": pl.Float64,
            "entropy": pl.Float64,
            "score_true_matching_pred_rank": pl.Float64,
            "pred_rank": pl.String,
        },
        strict=False,
    )
    df = best_hits.join(score_df, on=["id", "taxid"], how="left")
    taxids = best_hits.filter(
        ~pl.col("unclassified")
        & ~pl.col("id").str.ends_with("FULL")
        & ~pl.col("id").str.ends_with("TRIMMED")
    )["taxid"].to_list()
    if not taxids:
        summary_stats = {
            "common_rank": "ALL_UNCLASSIFIED",
            "common_taxid": "ALL_UNCLASSIFIED",
            "gini": "NA",
        }
    else:
        containing_rank, common_id, gini = get_common_taxid(
            taxids,
            G,
            ranks=scored_ranks,
        )
        summary_stats = {
            "common_rank": containing_rank,
            "common_taxid": common_id,
            "gini": gini,
        }
    df.write_csv(OUTPUT["best_hits"])
    with open(OUTPUT["summary_stats"], "w") as f:
        json.dump(summary_stats, f)


def score_modeling():
    import statsmodels.formula.api as smf

    from env import all_result_paths, model_relations

    # TODO: finish this up with the other metrics as targets
    # Can include evolutionary novelty,
    # Motif spatial stats e.g. cv and euclidean distance
    # Could also include consistency scores, but would need to aggregate by the function
    # TODO: but you could also do CCA or something similar,
    # combining all the metrics as dependent variables
    # https://www.cambridge.org/core/books/applied-mixed-model-analysis/multivariate-mixed-model-analysis/24F30835C3D1A00EA835A8AA9251F27D

    spec = (
        (
            "nuc_similarity",
            "-to_prompt",
            "",
            lambda df: df.with_columns(
                match_percent=pl.col("n_matches")
                / pl.min_horizontal("length1", "length2")
            ),
            "match_percent",
        ),
        (
            "generated",
            "",
            ".csv",
            lambda df: df.rename({"score": "sequence_log_prob"}),
            "sequence_log_prob",
        ),
    )
    results = []
    for metric, suffix, ext, fn, target_col in spec:
        all_comp = all_result_paths(
            model_relations(PARAMS["model_dict"]),
            PARAMS["prompts"],
            metric,
            Path(PARAMS["outdir"]),
            suffix=suffix,
            ext=ext,
        )
        df = pl.concat(
            [
                pl.read_csv(row["path"]).with_columns(
                    pl.lit(row[v]).alias(v) for v in ["prompt", "temperature", "model"]
                )
                for row in all_comp.iter_rows(named=True)
            ]
        ).pipe(fn)
        model = smf.mixedlm(
            f"{target_col} ~ temperature + C(model)",
            data=df.to_pandas(),
            groups=df["prompt"].to_list(),
            re_formula="~prompt",  # TODO: check if this works
            # to specify prompt to also have a random slope
            # See https://www.statsmodels.org/stable/examples/notebooks/generated/mixed_lm_example.html
        )
        model = model.fit()
        result = pl.from_pandas(model.params.reset_index()).rename(
            {"index": "parameter", "0": "value"}
        )
        results.append(
            result.with_columns(pl.lit(f"{metric}-{target_col}").alias("metric"))
        )
    final: pl.DataFrame = pl.concat(results)
    final.write_csv(OUTPUT[0])


def sort_mmseqs_hits():
    """
    Sort by evalue then bitscore ranking i.e. pick sequences with the lowest evalue,
    (likely to have multiple sequences with the same evalue)
    then get the best hit by bitscore
    """
    dfs = []
    for top in INPUT:
        db = Path(top).parent.stem
        df = pl.read_csv(top, separator="\t").with_columns(
            rank=pl.col("evalue").rank().over("query")
        )
        best_evalue = df.group_by("query").agg(min_rank=pl.col("rank").min())
        df = (
            df.join(best_evalue, on="query")
            .filter(pl.col("rank") == pl.col("min_rank"))
            .drop(["rank", "min_rank"])
            .group_by("query")
            .agg(pl.all().top_k_by(k=1, by="bits"))
            .explode(pl.all().exclude("query"))
            .with_columns(pl.lit(db).alias("query_db"))
        )
        dfs.append(df)
    pl.concat(dfs, how="diagonal relaxed").write_csv(OUTPUT[0])


def fmt_prompts():
    header: str = WC["prompt"]
    data: dict = PARAMS["prompt2data"][header]
    prompt_full = data["file_full"]

    if data["file"]:
        prompt_seq = str(SeqIO.read(data["file"], "fasta").seq)
    else:
        prompt_seq = data["seq"]
    with open(OUTPUT["prompt"], "w") as f:
        f.write(f">{header}\n{prompt_seq}")

    full_seq = SeqIO.read(prompt_full, "fasta")
    trimmed = SeqRecord(Seq(str(full_seq.seq).removeprefix(prompt_seq)))
    if data.get("prompt_from_full", True):
        assert str(trimmed.seq) != str(full_seq.seq), (
            "ERROR: could not trim full sequence. Ensure prompt is 100% derived from full sequence"
        )

    for seq, suffix in zip((full_seq, trimmed), ("", "_trimmed")):
        translated = translate(seq).sequence
        if suffix:
            sf = suffix.replace("_", "-").upper()
        else:
            sf = "-FULL"
        Path(OUTPUT[f"full{suffix}"]).write_text(f">{header}{sf}\n{str(seq.seq)}")
        Path(OUTPUT[f"aa{suffix}"]).write_text(f">{header}{sf}\n{translated}")


def extract_distances():
    from Bio import Phylo

    min_dist: pl.DataFrame = get_nearest_dist(
        INPUT["dist"], prefix=PARAMS["query_prefix"]
    ).rename({"node": "nearest", "value": "distance_to_nearest"})
    tree = Phylo.read(INPUT["tree"], "newick")
    assert tree.rooted, "Tree must be rooted"
    min_dist = min_dist.with_columns(
        pl.col("query")
        .map_elements(lambda x: tree.distance(x), return_dtype=pl.Float64)
        .alias("distance_to_root")
    )
    min_dist.write_csv(OUTPUT[0])


if rule_fn := globals().get(snakemake.rule):
    rule_fn()
