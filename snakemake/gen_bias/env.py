#!/usr/bin/env python3

from __future__ import annotations

import pickle
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Literal, TypeAlias

import cattrs
import networkx as nx
import pandera.polars as pa
import polars as pl
import pytest
import yaml
from attrs import asdict, define, field, validators
from Bio import SeqIO
from snakemake.io import expand
from yte import process_yaml


def cols_not_all_null(data: pa.PolarsData, a: str, b: str) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(a).is_not_null() | pl.col(b).is_not_null())


def check_fasta(file: str) -> bool:
    try:
        record = SeqIO.read(file, "fasta")
        return len(record) > 0
    except (ValueError, FileNotFoundError):
        return False


NCBI_TAX_SCHEMA: dict[str, pl.DataType] = {
    "tax_id": pl.UInt32,
    "parent_tax_id": pl.UInt32,
    "rank": pl.String,
    "embl_code": pl.String,
    "division_id": pl.UInt16,
    "inherited_div_flag": pl.Boolean,
    "genetic_code_id": pl.UInt8,
    "inherited_gc_flag": pl.Boolean,
    "mitochondrial_genetic_code_id": pl.UInt8,
    "inherited_mgc_flag": pl.Boolean,
    "genbank_hidden_flag": pl.Boolean,
    "hidden_subtree_root_flag": pl.Boolean,
    "comments": pl.String,
}

BIOTYPES: list[str] = [
    # Protein coding
    "protein_coding",
    "protein_coding_CDS_not_defined",
    "protein_coding_LoF",
    "nonsense_mediated_decay",
    "stop_codon_readthrough",
    "readthrough_transcript",
    # Immunoglobulin / T cell receptor genes
    "IG_C_gene",
    "IG_D_gene",
    "IG_J_gene",
    "IG_V_gene",
    "TR_C_gene",
    "TR_D_gene",
    "TR_J_gene",
    "TR_V_gene",
    # Pseudogenes
    "pseudogene",
    "IG_pseudogene",
    "polymorphic_pseudogene",
    "processed_pseudogene",
    "unprocessed_pseudogene",
    "unitary_pseudogene",
    "transcribed_pseudogene",
    "transcribed_processed_pseudogene",
    "transcribed_unprocessed_pseudogene",
    "transcribed_unitary_pseudogene",
    "translated_pseudogene",
    # Processed transcript / long non-coding
    "processed_transcript",
    "lncRNA",
    "lincRNA",
    "antisense",
    "3prime_overlapping_ncRNA",
    "macro_lncRNA",
    "non_coding",
    "retained_intron",
    "sense_intronic",
    "sense_overlapping",
    # Small non-coding
    "ncRNA",
    "miRNA",
    "misc_RNA",
    "piRNA",
    "rRNA",
    "siRNA",
    "snRNA",
    "snoRNA",
    "tRNA",
    "vault_RNA",
    # Other
    "TEC",
]

TARGETS: TypeAlias = Literal[
    "nuc_similarity",
    "motifs_spatial_distribution",
    "motifs",
    "motifs_distances",
    "protein_descriptors",
    "generated",
    "aa_similarity",
    "nuc_composition",
    "aa_composition",
]

SCHEMA: pa.DataFrameSchema = pa.DataFrameSchema(
    {
        "name": pa.Column(
            str,
            unique=True,
            checks=pa.Check(
                lambda x: x.lazyframe.select(~pl.col(x.key).str.contains("-"))
            ),
        ),
        "perturbed": pa.Column(bool, nullable=True),
        "file": pa.Column(
            str,
            nullable=True,
            checks=pa.Check(check_fasta, element_wise=True),
        ),
        "file_full": pa.Column(  # FASTA file containing the original
            # sequence of the prompt
            str,
            checks=pa.Check(check_fasta, element_wise=True),
        ),
        "seq": pa.Column(str, nullable=True),
        "n": pa.Column(int, nullable=True),
        "taxid": pa.Column(str, coerce=True),
        "biotype": pa.Column(str, checks=pa.Check.isin(BIOTYPES)),
        "has_5p_utr": pa.Column(bool),
        "proportion": pa.Column(float),
        "gen_length": pa.Column(int),
        "motif_file": pa.Column(
            str,
            nullable=True,
            checks=pa.Check(lambda x: Path(x).exists(), element_wise=True),
        ),
        "prompt_from_full": pa.Column(bool, nullable=True, coerce=True),
        "batch_size": pa.Column(
            int, nullable=True, checks=pa.Check.greater_than(0), coerce=True
        ),
        "collapse_by_support": pa.Column(
            int, nullable=True, coerce=True, checks=pa.Check.greater_than_or_equal_to(0)
        ),
        "tree_file": pa.Column(
            str,
            checks=pa.Check(lambda x: Path(x).exists(), element_wise=True),
        ),
        "tree_msa_file": pa.Column(
            str,
            checks=pa.Check(lambda x: Path(x).exists(), element_wise=True),
        ),
        "tree_labels": pa.Column(
            str,
            nullable=True,
            checks=pa.Check(lambda x: Path(x).exists(), element_wise=True),
        ),
    },
    checks=pa.Check(cols_not_all_null, a="file", b="seq"),
    strict="filter",
)


@define
class ModelParams:
    script: (
        str  # the model generation script, either <name>.sh or <name>.py e.g. evo2.py
    )
    kws: dict = field(factory=dict)
    resources: str | None = None


@define
class MotifMetrics:
    scale_type: Literal["linear", "logarithmic"]
    min_motifs: int  # Minimum number of motifs for a sequence to be considered for
    # spatial analysis
    n_scales: int  # Number of scales for spatial correlation
    width_range: tuple[int, int]
    n_sample: int = (
        100  # Number of samples for generating spatial coefficient of variation (CV)
    )
    allowed_motifs: list = field(factory=list)
    # confidence interval
    confidence_level: float = 0.975  # Confdence level for spatial CV


@define
class FindMotifs:
    default: str
    thresh: float = 1e-5


@define
class BetweenHparams:
    param: str
    prompt: str
    model: str
    custom_compare: list[str] | None = None


@define
class BetweenModels:
    param: str
    param_value: str
    prompt: str
    custom_compare: list[str] | None = None


@define
class BetweenPrompts:
    group_name: str
    param: str
    param_value: str
    model: str
    prompts_compare: list[str]
    custom_compare: list[str] | None = None


@define
class PlacementMetrics:
    d_n_perm: int = 100  # Number of permutations used to compute d statistic


@define
class ComparisonGroups:
    between_hyperparameters: list[BetweenHparams] = field(factory=list)
    between_models: list[BetweenModels] = field(factory=list)
    between_prompts: list[BetweenPrompts] = field(factory=list)


@define
class ParasailParams:
    fn: str = "sw_stats_striped_16"
    gap_extend: int = 1
    gap_open: int = 10
    matrix: str = "blosum62"
    batch_size: int = 0
    match: int = 1
    mismatch: int = 0


def digraph_from_nodes(file: str | Path) -> nx.DiGraph:
    """
    Construct digraph from NCBI `nodes.dmp` file or GML version of
    it
    """
    file = Path(file) if isinstance(file, str) else file
    edges_to_add = []
    G = nx.DiGraph()
    df = pl.read_csv(
        file,
        separator="|",
        header=0,
        names=list(NCBI_TAX_SCHEMA.keys()) + ["_ext"],
        converters={"tax_id": int, "parent_tax_id": int},
    )
    df["rank"] = df["rank"].str.strip()
    rank2taxids = defaultdict(set)
    for _, row in df.iter_rows():
        G.add_node(row["tax_id"], rank=row["rank"])
        edges_to_add.append((row["parent_tax_id"], row["tax_id"]))
        rank2taxids[row["rank"]].add(row["tax_id"])
    G.add_edges_from(edges_to_add)
    G.graph["rank2taxids"] = rank2taxids
    return G


@define
class SnakeEnv:
    huggingface: str
    rng: int
    models: dict[str, ModelParams]
    slurm_time_limit: str
    resources: dict = field(validator=validators.instance_of(dict))
    n: int
    fimo: FindMotifs
    scored_ranks: list[str]
    motif_metrics: MotifMetrics
    meta: pl.DataFrame = field(
        converter=lambda x: pl.read_csv(
            x, null_values="NA", schema_overrides={"n": pl.Int64}
        )
        if not isinstance(x, pl.DataFrame)
        else x
    )
    outdir: Path = field(converter=Path)
    k2_dbs: dict[str, Path] = field(
        converter=lambda x: {k: Path(v) for k, v in x.items()}
    )
    mmseqs_dbs: dict[str, Path] = field(
        converter=lambda x: {k: Path(v) for k, v in x.items()}
    )
    taxonkit_db: Path = field(converter=Path)
    taxonomy_pkl: Path = field(converter=Path)
    tmp: Path = field(converter=Path)
    threads: dict[str, int] = field(factory=dict)
    singularity: dict = field(factory=dict)
    gen_batch_size: int = 15
    with_modal: bool = False
    parasail: ParasailParams = field(factory=ParasailParams)
    placement_metrics: PlacementMetrics = field(factory=PlacementMetrics)
    resource_mappings: dict[str, str] = field(factory=dict)
    prompts: list[str] = field(init=False, factory=list)
    prompt2data: dict[str, dict] = field(init=False, factory=dict)
    comparison_groups: ComparisonGroups = field(factory=ComparisonGroups)
    prompt_group_lookup: dict[tuple[str, str, str, str], list[str]] = field(
        init=False, factory=dict
    )

    def __attrs_post_init__(self):
        self.meta = SCHEMA.validate(self.meta).with_columns(
            pl.col("biotype").is_in(BIOTYPES[:6]).alias("coding")
        )
        if not self.tmp.exists():
            self.tmp.mkdir()
        self.prompts.extend(self.meta["name"].to_list())
        self.prompt2data = self.meta.rows_by_key("name", unique=True, named=True)
        for db in self.mmseqs_dbs.values():
            assert db.exists(), f"mmseqs2 database '{db}' doesn't exist"
        assert self.taxonkit_db.exists()
        for file in ("names", "nodes", "delnodes", "merged"):
            assert (
                self.taxonkit_db / f"{file}.dmp"
            ).exists(), f"Error: {file}.dmp is missing from taxonkit database"
        if not self.taxonomy_pkl.exists():
            g = digraph_from_nodes(self.taxonkit_db / "nodes.dmp")
            with open(self.taxonomy_pkl, "wb") as f:
                pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)
        if self.with_modal and "generate" in self.resource_mappings:
            del self.resource_mappings["generate"]
        for pg in self.comparison_groups.between_prompts:
            self.prompt_group_lookup[
                (pg.group_name, pg.model, pg.param, pg.param_value)
            ] = pg.prompts_compare

    def get_motif_file(self, prompt: str) -> str:
        return (
            self.prompt2data[prompt].get("motif_file", self.fimo.default)
            or self.fimo.default
        )

    def get_threads(self, rule: str) -> int:
        return self.threads.get(rule, 1)

    def get_resources(self, rule: str) -> dict:
        if mapped := self.resource_mappings.get(rule):
            val = self.resources.get(mapped, {})
        else:
            val = {}
        if threads := self.get_threads(rule) > 1:
            val["cpus-per-task"] = threads
        return val

    def model_image(self, key: str) -> str | None:
        if self.with_modal:
            return None
        val = self.singularity.get("generate", {})
        if isinstance(val, dict):
            return val.get(key)
        return val

    def model_res(self, key: str) -> dict:
        res = self.models[key].resources
        return self.resources[res] if res else {}

    def model_kws(self, key: str) -> str:
        return " ".join(
            [f"--{k} {v}" if v else f"--{k}" for k, v in self.models[key].kws.items()]
        )

    def model_script(self, key: str) -> str:
        """
        Return the `script` field for the entry in self.models
        """
        return self.models[key].script

    def get_outputs(self) -> dict:
        """Return a dictionary of all workflow outputs, as input to the top-level rule"""
        results = defaultdict(list)
        for d, ext in [
            ("generated", ["fasta", "csv"]),
            ("motifs", "tsv"),
            ("taxonomy_mmseqs", "csv"),
            ("taxonomy_k2", (("all", "best_hits"), "csv")),
            ("taxonomy_k2", (("summary",), "json")),
            ("nuc_similarity", (("self", "to_prompt"), "csv")),
            ("nuc_composition", (("self", "to_prompt"), "parquet")),
            ("nuc_composition", "csv"),
            ("motifs_distances", (("self", "to_prompt"), "parquet")),
            ("motifs_distances", (("summary",), "csv")),
            ("motifs_spatial_distribution", (("cv",), "csv")),
            ("motifs_spatial_distribution", (("spatial_correlation",), "parquet")),
            ("aa_similarity", (("self", "to_prompt"), "csv")),
            ("aa_composition", (("self", "to_prompt"), "parquet")),
            ("aa_composition", "csv"),
            ("protein_descriptors", (("means", "raw"), "csv")),
            ("evo_dist", (("labelled_tree", "epa_result"), "newick")),
            ("evo_dist", (("edpl_list", "edpl_histogram"), "csv")),
            ("evo_dist", (("profile", "per_query"), "tsv")),
            ("evo_dist", (("epa_result",), "jplace")),
        ]:
            kws = {"m": self.models.keys(), "p": self.prompts}
            if isinstance(ext, str):
                results[d].extend(expand(f"{self.outdir}/{d}/{{m}}/{{p}}.{ext}", **kws))
            elif isinstance(ext, list):
                results[d].extend(
                    expand(f"{self.outdir}/{d}/{{m}}/{{p}}.{{e}}", e=ext, **kws)
                )
            else:
                suffixes, ext = ext
                results[d].extend(
                    expand(
                        f"{self.outdir}/{d}/{{m}}/{{p}}-{{t}}.{ext}", t=suffixes, **kws
                    )
                )
        comparison_files = [
            "sequence_similarity_composition_corr.csv",
            "distribution_wins.csv",
        ]
        for m in ["prompt_comparison.csv", "physicochemical.csv"]:
            results["metrics"].append(f"{self.outdir}/{m}")
        for file in comparison_files:
            for hpc in self.comparison_groups.between_hyperparameters:
                path = self.outdir / "c_between_hyperparameters"
                results["comparisons"].append(path / f"{hpc.prompt}-{hpc.model}/{file}")
            for mc in self.comparison_groups.between_models:
                path = self.outdir / "c_between_models"
                results["comparisons"].append(
                    path / f"{mc.prompt}-{mc.param}-{mc.param_value}/{file}"
                )
            for pc in self.comparison_groups.between_prompts:
                path = self.outdir / "c_between_prompts"
                results["comparisons"].append(
                    path
                    / f"{pc.group_name}-{pc.model}-{pc.param}-{pc.param_value}/{file}"
                )
        return results

    @classmethod
    def new(cls, data: str | dict, with_yte: bool = True) -> SnakeEnv:
        if isinstance(data, str):
            assert Path(data).exists() and data.endswith(
                ".yaml"
            ), "Must pass a yaml file"
            with open(data, "r") as f:
                data = process_yaml(f) if with_yte else yaml.safe_load(f)
                return cattrs.structure(data, SnakeEnv)
        return cattrs.structure(data, SnakeEnv)

    def to_dict(self) -> dict:
        return asdict(self)


def model_relations(models: dict) -> dict:
    """
    Organize a `models` dictionary to group models by different hyperparameters of the
    same model and different models with the same hyperparameters

    Returns
    -------
    A dictionary with two entries
      - model_groups : dictionary mapping model name to a dictionary of hyperparameters
            list of models with any hyperparameters
      - param_groups : dictionary mapping (variable) hyperparameters to their different values
            which in turn map to models with those values
    val = {
        "model_groups": {
            "evo2_7b": {"temperature": {1: "evo2_t1", 0: "evo2_t0", 3: "evo2_t3"}},
            "GenomeOcean-4B": {"temperature": {0: "genome_ocean_t0", 1: "genome_ocean_t1"}},
        },
        "param_groups": {
            "temperature": {
                "0": {"evo2_7b": "evo2_t0", "GenomeOcean-4B": "genome_ocean_t0"}
            }
        },
    }
    """
    models = deepcopy(models)
    model_groups = defaultdict(lambda: defaultdict(dict))
    param_groups = defaultdict(lambda: defaultdict(dict))
    for mname, v in models.items():
        kws: dict = v.get("kws", {})
        if not kws:
            continue
        model = kws.pop("model_name")
        if not model:
            continue
        for hparam, val in kws.items():
            model_groups[model][hparam][val] = mname
            param_groups[hparam][val][model] = mname
    result = {"model_groups": defaultdict(dict), "param_groups": defaultdict(dict)}
    for key, dct in (("model_groups", model_groups), ("param_groups", param_groups)):
        for outer, inner in dct.items():
            for k, vals in inner.items():
                if len(vals) > 1:
                    result[key][outer][k] = vals
    return result


def all_result_paths(
    relations: dict,
    prompts: list,
    target_output: TARGETS,
    outdir: Path,
    suffix: str = "",
    ext: str = "csv",
    check_exists: bool = True,
) -> pl.DataFrame:
    tmp = defaultdict(list)
    o: Path = outdir / target_output
    for mg, param_dict in relations["model_groups"].items():
        for param, vals_dict in param_dict.items():
            for val, name in vals_dict.items():
                for prompt in prompts:
                    tmp["model"].append(mg)
                    tmp[param].append(float(val))
                    file: Path = o / name / f"{prompt}{suffix}.{ext}"
                    if check_exists and not file.exists():
                        raise ValueError(f"Expected file `{file}` doesn't exist")
                    tmp["path"].append(str(file))
                    tmp["prompt"].append(prompt)
    return pl.DataFrame(tmp)


def create_comparison_groups(
    relations: dict,
    how: Literal["between_param_values", "between_models", "between_prompts"],
    target_output: TARGETS,
    outdir: Path,
    prompt: str | None = None,
    model: str | None = None,
    param: str | None = None,
    param_value: str | None = None,
    prompts_compare: list[str] | None = None,
    check_exists: bool = True,
    suffix: str = "",
    prefix: str = "",
    ext: str = "csv",
    custom_compare: list[str] | None = None,
) -> dict[str, Path]:
    """Organize workflow outputs into groups for comparison

    Parameters
    ----------
    how : str
        between_param_values - varies parameter values,
          controls for model, prompt, and the parameter type.
        between_models - varies generation model,
          controls for parameter value, prompt, and the parameter type
        between_prompts - varies prompt
          controls for model, prompt, and the parameter type
    custom_compare : list[str] | None
        Optional name of models to always include in the comparison
    Returns
    -------
    Dictionary mapping name of independent variable to output file


    """
    o: Path = outdir / target_output
    if how == "between_param_values":
        assert (
            model is not None and prompt is not None and param is not None
        ), "The prompt, model, parameter group must be given when comparing across hyperparameters"
        result = {
            k: o / v / f"{prefix}{prompt}{suffix}.{ext}"
            for k, v in relations["model_groups"][model][param].items()
        }
    elif how == "between_models":
        assert (
            param_value is not None and prompt is not None and param is not None
        ), "The prompt, parameter value, parameter group must be given when comparing across models"
        result = {
            k: o / v / f"{prefix}{prompt}{suffix}.{ext}"
            for k, v in relations["param_groups"][param][param_value].items()
        }
    else:
        assert (
            param_value is not None
            and prompts_compare is not None
            and param is not None
            and model is not None
        ), "The prompts to compare, parameter value, parameter group must be given when comparing across prompts"
        result = {
            p: o
            / relations["model_groups"][model][param][param_value]
            / f"{prefix}{p}{suffix}.{ext}"
            for p in prompts_compare
        }
        if custom_compare is not None and custom_compare:
            for c in custom_compare:
                result.update(
                    {c: o / c / f"{prefix}{p}{suffix}.{ext}" for p in prompts_compare}
                )
    if (
        custom_compare is not None
        and custom_compare
        and how in {"between_models", "between_param_values"}
    ):
        result.update(
            {c: o / c / f"{prefix}{prompt}{suffix}.{ext}" for c in custom_compare}
        )
    if check_exists:
        for k, v in result.items():
            assert v.exists(), f"file {v} does not exist"
    return result


@pytest.fixture
def wd() -> Path:
    from pyhere import here

    return here("snakemake", "gen_bias")


def test_env(wd) -> SnakeEnv:
    with open(wd / "env.yaml", "r") as f:
        data = process_yaml(f)
    with open(wd / "test_env.yaml", "r") as f:
        data.update(process_yaml(f))
    print(data)
    return SnakeEnv.new(data)


def test_comparison_groups(wd):
    with open(wd / "all_models.yaml", "r") as f:
        relations = model_relations(process_yaml(f)["models"])

    create_comparison_groups(
        relations,
        how="between_param_values",
        outdir=wd,
        target_output="nuc_similarity",
        prompt="e_coli_16s_no_v",
        model="evo-1-131k-base",
        param="temperature",
    )
    create_comparison_groups(
        relations,
        how="between_models",
        outdir=wd,
        target_output="nuc_similarity",
        prompt="e_coli_16s_no_v",
        param="temperature",
        param_value="0.4",
    )
    create_comparison_groups(
        relations,
        how="between_models",
        outdir=wd,
        target_output="nuc_similarity",
        prompts_compare=[  # TODO: make this a parameter in env yaml
            "e_coli_16s_v1_v3",
            "e_coli_16s_v1_v6",
            "d_yakuba_coi_forward",
        ],
        model="evo-1-131k-base",
        param="temperature",
        param_value="0.4",
    )


def test_full() -> SnakeEnv:
    from pyhere import here

    wd = here("snakemake", "gen_bias")
    with open(wd / "env.yaml", "r") as f:
        data = process_yaml(f)
    with open(wd / "all_models.yaml", "r") as f:
        data.update(process_yaml(f))
    print(data)
    return SnakeEnv.new(data)
