import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from common import RUNS, tokenizer
from score import compare, read_jsonl, score


FIELDS = ["name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens"]


def plot_rewards():
    log = json.loads((RUNS / "grpo_log.json").read_text())
    steps = [r["step"] for r in log if "reward" in r]
    rewards = [r["reward"] for r in log if "reward" in r]
    window = 10
    smooth = [mean(rewards[i - window:i]) for i in range(window, len(rewards) + 1)]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.plot(steps, rewards, color="#82afce", lw=1.4, label="За шаг")
    ax.plot(steps[window - 1:], smooth, color="#144c64", lw=2.5, label="Среднее за 10 шагов")
    ax.set(title="GRPO · Доля верных решений при обучении", xlabel="Шаг оптимизатора",
           ylabel="Средняя награда", ylim=(0, 1), xlim=(1, steps[-1]))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.savefig("reward_curve.png", dpi=180)
    plt.close(fig)


def evaluate():
    tok = tokenizer()
    dev = read_jsonl("data/dev.jsonl")[0]
    results = {}
    with open("experiments.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        for name in ("base", "dpo", "dpo_beta", "grpo"):
            rows = read_jsonl(RUNS / f"dev_{name}.jsonl")[0]
            result = results[name] = score(rows, dev)
            lengths = [len(tok.encode(row["text"], add_special_tokens=False)) for row in rows]
            stats = {} if name == "base" else json.loads((RUNS / f"{name}.json").read_text())
            writer.writerow(dict(
                name=name, method=name.split("_")[0], generations=stats.get("generations", 0),
                train_minutes=round(stats.get("train_minutes", 0), 3), dev_accuracy=result["accuracy"],
                mean_answer_tokens=round(mean(lengths), 3),
            ))
            print(name, f"accuracy={result['accuracy']:.2%}", f"format={result['answer_share']:.2%}",
                  f"tokens={mean(lengths):.1f}")
            if name != "base":
                print(compare(result, results["base"]))
    plot_rewards()


if __name__ == "__main__":
    evaluate()
