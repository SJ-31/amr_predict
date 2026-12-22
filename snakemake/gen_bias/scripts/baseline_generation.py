#!/usr/bin/env python3

import argparse
import random
from csv import DictWriter
from pathlib import Path

import numpy as np
from Bio import SeqIO


def parse_args() -> dict:
    parser = argparse.ArgumentParser(
        description="Generate sequences using the Evo model."
    )
    parser.add_argument(
        "-x",
        "--prefix",
        default="rand_",
        help="Prefix to use for generated sequences",
        action="store",
    )
    parser.add_argument(
        "--prompt", type=str, default="ACGT", help="Prompt for generation"
    )
    parser.add_argument(
        "--prompt_full", default="ACGT", help="Full sequence of prompt", action="store"
    )
    parser.add_argument(
        "--num", type=int, default=3, help="Number of sequences to sample at once"
    )
    parser.add_argument(
        "-t", "--type", default="composition", help="Baseline type", action="store"
    )
    parser.add_argument("--model_name", default=None, help="", action="store")
    parser.add_argument(
        "--prepend_prompt_to_output",
        help="Prepend prompt to output sequences.",
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--seq_len", type=int, default=100, help="Maximum sequence length"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=random.randint(0, 999999999),
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--batch_size",
        default=15,
        help="Number of sequences to generate in each call, to reduce memory consumption",
        action="store",
        type=int,
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="Device for generation"
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Output file", action="store"
    )
    parser.add_argument(
        "--subtract_prompt_len",
        default=False,
        help="Subtract the length of the prompt from the maximum sequence length",
        action="store_true",
    )
    parser.add_argument(
        "--output_scores", default=None, help="CSV file to store scores", action="store"
    )

    args = vars(parser.parse_args())
    return args


def main(args: dict):
    random.seed(args["seed"])
    rng = np.random.default_rng(args["seed"])
    prompt, prompt_full = [
        SeqIO.read(args[key], "fasta") if Path(args[key]).exists() else args[key]
        for key in ("prompt", "prompt_full")
    ]
    if args["subtract_prompt_len"]:
        args["seq_len"] = args["seq_len"] - len(prompt)
    seq_len = args["seq_len"]
    output_scores = rng.random(args["num"])
    if args["type"] == "composition":
        chars = list(set(str(prompt_full.seq)))
        freqs = [prompt_full.count(c) / len(prompt_full) for c in chars]
        seqs = [
            "".join(rng.choice(chars, size=seq_len, p=freqs).tolist())
            for _ in range(args["num"])
        ]
    else:
        raise ValueError(f"Baseline type {args['type']} not yet supported")
    if args["prepend_prompt_to_output"]:
        print("Prepending prompt...")
        seqs = [s if s.startswith(prompt) else prompt + s for s in seqs]
    as_fasta = [f">{args['prefix']}{i}\n{s}" for i, s in enumerate(seqs)]
    with open(args["output"], "w") as f:
        f.write("\n".join(as_fasta))
    if args["output_scores"]:
        with open(args["output_scores"], "w") as f:
            writer = DictWriter(f, ["id", "score"])
            writer.writeheader()
            for i, score in enumerate(output_scores):
                writer.writerow({"id": f"{args['prefix']}{i}", "score": score})


if __name__ == "__main__":
    args = parse_args()
    main(args)
