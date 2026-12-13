library(here)
source(here("snakemake", "gen_bias", "main.R"))

testfile <- "/home/shannc/Downloads/test.hdf5"

res <- read_pca_result(testfile)
