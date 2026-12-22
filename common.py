import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from score import read_jsonl


MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 42
TASKS = 500
GROUP = 4
LIMIT = 256
TEMPERATURE = 0.8
RUNS = Path("runs")
SYSTEM = (
    "Solve the math problem with a few short calculations. Use plain text, one step per line. "
    "Finish with a separate line containing #### followed by the final number only. "
    "Do not use LaTeX, units or extra text on the final line."
)
EXAMPLE = (
    "Carrie is making punch. She adds 6 12-oz cans of Mountain Dew, 28 oz of ice, "
    "and a 40 oz bottle of fruit juice. How many 10 oz servings of punch does Carrie have?"
)
SOLUTION = "Mountain Dew: 6 * 12 = 72 oz.\nPunch: 72 + 28 + 40 = 140 oz.\nServings: 140 / 10 = 14.\n#### 14"
EVAL_EXAMPLES = [
    (
        "Out of the 150 students, 60% are girls and the rest are boys. Only 1/3 of the boys joined "
        "varsity clubs. How many of the boys did not join varsity clubs?",
        "Girls: 150 * 0.6 = 90.\nBoys: 150 - 90 = 60.\nJoined: 60 / 3 = 20.\nDid not join: 60 - 20 = 40.\n#### 40",
    ),
    (
        "Jackson has 5 times more money than Williams. Together, they have $150. "
        "How much money, in dollars, does Jackson have?",
        "Total parts: 5 + 1 = 6.\nOne part: 150 / 6 = 25.\nJackson: 25 * 5 = 125.\n#### 125",
    ),
    (
        "A book has 8 chapters. Beth has read 2 chapters in 3 hours. If she continues reading at "
        "that rate, in how many hours will she be able to finish reading the remaining chapters?",
        "Remaining chapters: 8 - 2 = 6.\nHours per chapter: 3 / 2 = 1.5.\nHours needed: 6 * 1.5 = 9.\n#### 9",
    ),
]


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def prompt(tok, question, evaluation=False):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": EXAMPLE},
        {"role": "assistant", "content": SOLUTION},
    ]
    if evaluation:
        for task, solution in EVAL_EXAMPLES:
            messages.append({"role": "user", "content": task})
            messages.append({"role": "assistant", "content": solution})
    messages.append({"role": "user", "content": question})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def training_rows():
    rows = read_jsonl("data/train.jsonl")[0]
    return random.Random(SEED).sample([r for r in rows if r["id"] != "tr_0002"], TASKS)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
