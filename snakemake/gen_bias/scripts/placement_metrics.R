library(ape)
library(glue)
library(tidyverse)

get_nearest <- function(tree, target_prefix) {
  nearest <- castor::find_nearest_tips(
    tree,
    target_tips = tree$tip.label[!str_detect(tree$tip.label, target_prefix)]
  )
  tibble(
    label = tree$tip.label,
    index_nearest = nearest$nearest_tip_per_tip,
    distance = nearest$nearest_distance_per_tip
  ) |>
    inner_join(
      tibble(
        index_nearest = seq_along(tree$tip.label),
        label_nearest = tree$tip.label
      ),
      by = join_by(index_nearest)
    ) |>
    filter(str_detect(label, glue("^{target_prefix}")))
}

main <- function() {
  tree_file <- snakemake@input[["tree"]]
  if (snakemake@params[["collapse_by_support"]]) {
    min_support <- snakemake@params[["collapse_by_support"]]
    tree <- phylo::read.tree(
      text = system2(
        "gotree",
        c("collapse", "support", "-s", min_support, "-i", tree_file),
        stdout = TRUE
      )
    )
  } else {
    tree <- phylo::read.tree(tree_file)
  }
  gen_prefix <- snakemake@params[["gen_prefix"]]
  d_n_perm <- snakemake@params[["d_n_perm"]]
  if (!is.rooted(tree)) {
    tree <- phytools::midpoint.root(tree)
  }
  df <- data.frame(
    names = tree$tip.label,
    generated = stringr::str_starts(tree$tip.label, gen_prefix)
  )

  nearest <- get_nearest(tree, gen_prefix)

  # Get D statistic for generated sequences
  phylo <- caper::comparative.data(tree, df, "names")
  res_d <- caper::phylo.d(phylo, binvar = generated, permut = d_n_perm)
  d_list <- list(
    D = res_d$DEstimate,
    Pval1 = res_d$Pval1,
    Pval0 = res_d$Pval0,
    Parameters = res_d$Parameters
  )
  jsonlite::write_json(
    d_list,
    snakemake@output[["d"]],
    pretty = TRUE,
    auto_unbox = TRUE
  )
}

main()
