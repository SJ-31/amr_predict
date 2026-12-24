library(ape)
library(checkmate)
library(glue)
library(tidyverse)

get_nearest <- function(tree, target_prefix) {
  nearest <- castor::find_nearest_tips(
    tree,
    target_tips = tree$tip.label[!str_starts(tree$tip.label, target_prefix)]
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

get_neighborhood <- function(tree, tips, n_forward = 5, n_backward = 5) {
  tb <- lapply(tips, \(t) {
    nb <- castor::extract_tip_neighborhood(
      tree,
      t,
      Nforward = n_forward,
      Nbackward = n_backward,
      include_subtree = FALSE # TODO: [2026-12-22 Tue] you could also include subtree comparisons
    )
    tibble(
      label = tree$tip.label[nb$neighbor_tips],
      index = seq_along(nb$neighbor_tips)
    ) |>
      mutate(query = t)
  }) |>
    bind_rows()
  jc <- pivot_wider(
    mutate(tb, val = 1),
    id_cols = query,
    names_from = label,
    values_from = val,
    values_fill = 0
  ) |>
    select(-query) |>
    vegan::vegdist(method = "jaccard")
  list(neighbors = tb, jaccard = 1 - jc)
}

main <- function() {
  tree_file <- snakemake@input[["tree"]]
  prompt_full <- read.FASTA(snakemake@input[["prompt_full"]])

  if (snakemake@params[["collapse_by_support"]]) {
    min_support <- snakemake@params[["collapse_by_support"]]
    tree <- read.tree(
      text = system2(
        "gotree",
        c("collapse", "support", "-s", min_support, "-i", tree_file),
        stdout = TRUE
      )
    )
  } else {
    tree <- read.tree(tree_file)
  }

  if (!file.exists(snakemake@params[["tree_labels"]])) {
    tax_labels <- read_tsv(
      I(system2(
        "taxonkit",
        c("lineage", "-n", "-r"),
        input = tree$tip.label,
        stdout = TRUE
      )),
      col_names = c("taxid", "lineage", "name", "rank")
    )
  } else {
    tax_labels <- read_tsv(snakemake@params[["tree_labels"]])
    assert_subset(colnames(tax_labels), c("taxid", "lineage", "name", "rank"))
    stopifnot("taxid" %in% colnames(tax_labels), "taxid must be a column name")
  }

  gen_prefix <- snakemake@params[["gen_prefix"]]
  d_n_perm <- snakemake@params[["d_n_perm"]]
  if (!is.rooted(tree)) {
    tree <- phytools::midpoint.root(tree)
  }
  prefix_mask <- str_starts(tree$tip.label, gen_prefix)
  df <- data.frame(
    names = tree$tip.label,
    generated = prefix_mask
  )

  nearest <- get_nearest(tree, gen_prefix) |>
    rename(dist_nearest = distance) |>
    left_join(tax_labels, by = join_by(x$label_nearest == y$taxid)) |>
    mutate(
      dist_prompt = map_dbl(
        label,
        \(x) {
          castor::get_pairwise_distances(tree, x, names(prompt_full)[1])
        }
      )
    ) |>
    relocate(c("label", starts_with("dist")), .before = everything())

  neighborhoods <- get_neighborhood(
    tree,
    prefix_mask,
    n_forward = snakemake@params[["neighbors_n_forward"]],
    n_backward = snakemake@params[["neighbors_n_backward"]]
  )

  # Get D statistic for generated sequences
  phylo <- caper::comparative.data(tree, df, "names")
  res_d <- caper::phylo.d(phylo, binvar = generated, permut = d_n_perm)
  d_list <- list(
    D = res_d$DEstimate,
    jaccard_neighbors_mean = mean(neighborhoods$jaccard),
    D_Pval1 = res_d$Pval1,
    D_Pval0 = res_d$Pval0,
    D_Parameters = res_d$Parameters
  )

  # Write outputs
  jsonlite::write_json(
    d_list,
    snakemake@output[["d"]],
    pretty = TRUE,
    auto_unbox = TRUE
  )
  write_csv(nearest, snakemake@output[["nearest"]])
}

if (exists("snakemake")) {
  main()
}
