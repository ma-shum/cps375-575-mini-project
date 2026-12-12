#!/usr/bin/env python3
"""Prepare a larger instruction-following file for a second SFT run.

The team's SFT baseline (tulu-general-epoch1) was trained on 8,000 rows of the
Tulu 3 mixture: 3,600 instruction-following rows, 2,800 rows of no_robots and
1,600 rows of FLAN. Monet's preparation script took the 3,600 from about 27,000
instruction-following rows that pass its filters. This script runs her
preparation again with that one number raised (16,000 by default), to find out
whether more instruction-following data helps on IFEval.

Everything else is Monet's code and Monet's settings. run_tulu_only.py in this
folder is her file, copied unchanged from the branch tulu_only of the team's
repository. The source (the train split of allenai/tulu-3-sft-mixture), the
seed (375), the renderer (role_colon), the filters, the limit of 1,024 tokens
per row, the removal of rows that share text with IFEval, MATH-500 or MBPP,
and the check of the written files are all hers.

Run it from the root of the repository:

    python larger_sft/prepare_larger_file.py

It reads the Tulu 3 mixture and the three benchmarks from Hugging Face (the
benchmarks only as lists of text to keep out of the data), writes the files to
data/tulu_general_16k/ and prints the row and token counts. It makes no call
to Tinker and needs no API key.
"""

import argparse
import sys
from pathlib import Path

# Monet's script lies next to this file. It is imported under the name "monet",
# so that every use of her code is easy to find below.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tulu_only as monet  # noqa: E402

INSTRUCTION_SOURCE = "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980"


def raise_instruction_quota(n_training_rows):
    """Change one number in Monet's table of row counts; return the old and the new entry.

    Her table GENERAL_QUOTAS gives, for each of the three sources, the number of
    rows for training, for validation and for her internal test. Only the first
    number of the instruction-following source changes.
    """
    old = monet.GENERAL_QUOTAS[INSTRUCTION_SOURCE]
    _, n_validation, n_test = old
    new = (n_training_rows, n_validation, n_test)
    # The entry is replaced inside her table, and the table stays the same object.
    # That matters: her function general_splits() took the table as a default
    # argument when it was defined. The assert stops the script if that changes.
    monet.GENERAL_QUOTAS[INSTRUCTION_SOURCE] = new
    assert monet.general_splits.__defaults__[0] is monet.GENERAL_QUOTAS
    return old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_instruction", type=int, default=16000,
                        help="Training rows to take from the instruction-following source (the baseline took 3,600).")
    parser.add_argument("--directory", type=Path, default=Path("data/tulu_general_16k"),
                        help="Folder to write. It must not exist yet: her script refuses to overwrite one.")
    args = parser.parse_args()
    if args.n_instruction < 1:
        raise SystemExit("--n_instruction must be at least 1")

    old, new = raise_instruction_quota(args.n_instruction)
    print(f"Instruction-following rows (train, validation, test): {old} -> {new}")
    print("Rows per source (train, validation, test):")
    for source, quota in monet.GENERAL_QUOTAS.items():
        print(f"  {source}: {quota}")
    n_train = sum(quota[0] for quota in monet.GENERAL_QUOTAS.values())
    print(f"Training rows in all: {n_train:,}")

    # Run her command "prepare-general" exactly as her own command line would,
    # with her default seed and renderer. Only the output folder is named here.
    print(f"\nRunning Monet's prepare-general into {args.directory} ...", flush=True)
    sys.argv = ["run_tulu_only.py", "prepare-general", "--directory", str(args.directory)]
    monet.main()
    print(f"\nDone. The files are in {args.directory}; the counts above are also in its summary.json.")


if __name__ == "__main__":
    main()
