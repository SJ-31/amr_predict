library(glue)
library(here)
library(ape)
library(caper)
source(here("main.R"))
source(here("scripts", "placement_metrics.R"))

testfile <- "/home/shannc/Downloads/test.hdf5"

remote <- glue("{dirname(dirname(here()))}/data/remote")
## res <- read_pca_result(testfile)
treedir <- glue("{remote}/ref_trees")

trees <- list(
  "ltp" = glue("{treedir}/LTP/subsampled_tree/tree.raxml.bestTree"),
  "coi" = glue("{treedir}/COI/sampled_2026-10-29.nwk")
)

alrt <- list(
  "ltp" = glue(
    "{treedir}/LTP/subsampled_tree/subsampled_genus_3_length_filter_aligned.fasta.raxml.supportSH"
  )
)


test_place <- glue(
  "{treedir}//LTP/subsampled_tree/2026-12-17_test_placement/gap/epa_result.newick"
)

collapsed <- read.tree(
  text = system2(
    "gotree",
    c("collapse", "support", "-s", 70, "-i", test_place),
    stdout = TRUE
  )
)

seq <- read.FASTA(
  "/home/shannc/Bio_SDD/stem_synology/chula_mount/shannc/repos/amr_predict/2026-09-16_gen_bias/.prompts_full_trimmed/e_coli_16s_v1_v6.fasta"
)

# Compute distances to prompt sequence (trimmed to remove the prompt)

labs <- read_tsv(
  I(system2(
    "taxonkit",
    c("lineage", "-n", "-r"),
    input = collapsed$tip.label,
    stdout = TRUE
  )),
  col_names = c("taxid", "lineage", "name", "rank")
)


placement <- read.tree(test_place)

library(ggtree)

nb <- get_neighborhood(
  placement,
  placement$tip.label[str_starts(placement$tip.label, "test_")]
)
