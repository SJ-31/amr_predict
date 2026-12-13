library(rhdf5)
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

# Plots to create
# - Distribution plots for CV and spatial correlation
# highlighting the natural vs. generated sequences
