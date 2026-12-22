import json
from time import perf_counter

import torch
from transformers import set_seed

from common import GROUP, RUNS, SEED, prompt, tokenizer, training_rows, write_json
from predict import BATCH_SIZE, generate, load_model
from score import is_correct


def collect():
    set_seed(SEED)
    RUNS.mkdir(exist_ok=True)
    tok = tokenizer()
    model = load_model("none")
    rows = training_rows()
    batch_size = BATCH_SIZE // GROUP
    pairs = []
    counts = [0] * (GROUP + 1)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with (RUNS / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            texts = generate(model, tok, [r["question"] for r in batch], GROUP)
            for i, row in enumerate(batch):
                answers = texts[i * GROUP:(i + 1) * GROUP]
                correct = [is_correct(text, row["answer"]) for text in answers]
                counts[sum(correct)] += 1
                sample = {"id": row["id"], "texts": answers, "correct": correct}
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                if any(correct) and not all(correct):
                    pairs.append({"prompt": prompt(tok, row["question"]),
                                  "chosen": answers[correct.index(True)],
                                  "rejected": answers[correct.index(False)]})
            stream.flush()
    write_json(RUNS / "pairs.json", pairs)
    write_json(RUNS / "sampling.json", {
        "generations": sum(counts) * GROUP, "pairs": len(pairs), "correct_histogram": counts,
        "minutes": (perf_counter() - start) / 60, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    })


if __name__ == "__main__":
    collect()
