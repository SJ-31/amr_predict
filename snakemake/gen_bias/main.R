library(rhdf5)
library(glue)
library(ggplot2)
library(tidyverse)

read_pca_result <- function(filename) {
  result <- list()
  result$x <- h5read(filename, "x") |> t()
  colnames(result$x) <- paste0("PC", seq(1, ncol(result$x)))
  result$x <- as_tibble(result$x)
  result$explained_variance <- h5read(filename, "explained_variance")
  result$explained_variance_ratio <- h5read(
    filename,
    "explained_variance_ratio"
  )
  meta_cols <- h5ls(filename) |>
    filter(group == "/meta") |>
    pluck("name")
  to_tb <- list()
  for (col in meta_cols) {
    to_tb[[col]] <- h5read(filename, paste0("meta/", col))
  }
  result$meta <- as_tibble(to_tb)
  result$meta$sequence_type <- ifelse(
    str_ends(
      result$meta$sequence_name,
      "TRIMMED"
    ),
    "prompt",
    "generated"
  )
  result
}

# TODO: Plots to create
# - Distribution plots for CV and spatial correlation
# highlighting the natural vs. generated sequences
# - Visualization of the impurity and common rank of a prompt group
# - Global visualization of the D statistic for all trees and jaccard
# similarity

#' Plot generated sequences placed on reference tree
#'
#' @description
#' @param d value of the d statistic from `phylo.d`
#' @param jaccard mean jaccard similarity of neighborhood sets
plot_placement <- function(tree, gen_prefix, prompt_name, d, jaccard) {
  library(ggtree)
  plot <- ggtree(tree) %<+%
    data.frame(
      node = seq_along(tree$tip.label),
      generated = str_starts(tree$tip.label, gen_prefix),
      size = ifelse(str_starts(tree$tip.label, gen_prefix), 1, NA)
    ) +
    geom_tippoint(aes(fill = generated, color = generated, size = size)) +
    ggtitle(
      prompt_name,
      subtitle = glue("D = {d}\nAverage Jaccard Distance = {jaccard}")
    ) +
    guides(fill = "none", color = "none", size = "none")
}
# TODO: [2026-12-25 Fri] use this in a rule
