library(glue)
library(here)
library(ape)
library(caper)
source(here("main.R"))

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
# NOTE: [2026-12-22 Tue] Need to use the unlabeled grafted tree and
# remap the labels again because R tools have trouble
# reading the placement tree after the labels have been assigned by gappa

collapsed <- read.tree(
  text = system2(
    "gotree",
    c("collapse", "support", "-s", 70, "-i", test_place),
    stdout = TRUE
  )
)


placement <- read.tree(test_place)

tree <- read.tree(alrt$ltp)
df <- data.frame(
  names = tree$tip.label,
  generated = sample(
    c(0, 1),
    length(tree$tip.label),
    replace = TRUE,
    prob = c(0.8, 0.2)
  )
)
tree <- phytools::midpoint.root(tree)
tree$node.label <- NULL # TODO: need to find some other way
# to retain the support of nodes. Or don't, and just report the metrics
# from this script

dfile <- "/home/shannc/Bio_SDD/stem_synology/chula_mount/shannc/repos/amr_predict/ref_trees/PDE12/dist.txt"


prefix <- "100"

# TODO: [2026-12-17 Thu] move these routines into a new script for
# `extract_distances`. Read the distances from gotree's output
# Thu Dec 17 16:36:21 2026 This is finished, but maybe add routines for computing summed distances,
# or the distance from the generated seqs to the prompt

# NOTE: Since you use ml trees, interpret min dist as the expected number of nucleotide changes
# to alter a biological sequence to a generated one

dist <- readr::read_tsv(dfile, col_names = FALSE, skip = 1)
colnames(dist) <- c("node", dist$X1)

no_queries <- dist |>
  dplyr::filter(!stringr::str_starts(node, prefix)) |>
  rowid_to_column(var = "index")

min_idx <- no_queries |>
  select(starts_with(prefix)) |>
  mutate(across(everything(), which.min)) |>
  distinct() |>
  pivot_longer(everything(), names_to = "query", values_to = "index")

joined <- no_queries |>
  pivot_longer(-c(index, node), names_to = "query") |>
  inner_join(min_idx, by = c("index", "query"))

write_tsv(joined, "TODO")
