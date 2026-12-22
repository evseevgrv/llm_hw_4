import argparse
import subprocess
import sys
from pathlib import Path

from common import RUNS


def run(*args):
    print(" ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def predict(name, split):
    adapter = "none" if name == "base" else Path("adapters") / name
    source = "data/dev.jsonl" if split == "dev" else "data/test_inputs.jsonl"
    output = RUNS / f"dev_{name}.jsonl" if split == "dev" else Path(f"test_answers_{name}.jsonl")
    if split == "test" or not output.exists():
        run("predict.py", "--adapter", adapter, "--input", source, "--output", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["base", "dpo", "grpo", "test", "all"], default="all", nargs="?")
    stage = parser.parse_args().stage
    RUNS.mkdir(exist_ok=True)
    if stage in ("base", "all"):
        predict("base", "dev")
    if stage in ("dpo", "all"):
        if not (RUNS / "sampling.json").exists():
            run("collect_pairs.py")
        for name in ("dpo", "dpo_beta"):
            if not (RUNS / f"{name}.json").exists():
                run("train.py", name)
            predict(name, "dev")
    if stage in ("grpo", "all"):
        if not (RUNS / "grpo.json").exists():
            run("train.py", "grpo")
        predict("grpo", "dev")
    if stage in ("test", "all"):
        run("evaluate.py")
        for name in ("base", "dpo", "grpo"):
            predict(name, "test")


if __name__ == "__main__":
    main()
