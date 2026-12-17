library(ape)

main <- function() {
  tree <- read.tree(snakemake@input[["tree"]])
  query_prefix <- snakemake@params[["query_prefix"]]
  d_n_perm <- snakemake@params[["d_n_perm"]]
  if (!is.rooted(tree)) {
    tree <- phytools::midpoint.root(tree)
  }
  df <- data.frame(
    names = tree$tip.label,
    generated = stringr::str_starts(tree$tip.label, query_prefix)
  )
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
