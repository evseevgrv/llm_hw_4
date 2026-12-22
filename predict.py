import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, LogitsProcessor

from common import LIMIT, MODEL, REVISION, TEMPERATURE, prompt, tokenizer
from score import extract_answer, read_jsonl


BATCH_SIZE = 32


class FinalLine(LogitsProcessor):
    def __init__(self, tok, prompt_length):
        self.prompt_length = prompt_length
        self.newline, self.marker = tok.encode("\n####", add_special_tokens=False)
        self.inline = tok.encode(" ####", add_special_tokens=False)[0]

    def __call__(self, input_ids, scores):
        generated = input_ids.shape[1] - self.prompt_length
        if generated in (LIMIT - 12, LIMIT - 11):
            text = input_ids[:, self.prompt_length:]
            missing = ~((text == self.marker) | (text == self.inline)).any(dim=1)
            token = self.newline if generated == LIMIT - 12 else self.marker
            scores[missing] = -torch.inf
            scores[missing, token] = 0
        return scores


def load_model(adapter):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map={"": "cuda:0"}
    )
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


@torch.inference_mode()
def generate(model, tok, questions, samples=1):
    inputs = tok([prompt(tok, q, evaluation=samples == 1) for q in questions], add_special_tokens=False,
                 padding=True, return_tensors="pt").to(model.device)
    if samples > 1:
        sampling = dict(temperature=TEMPERATURE, top_k=0, top_p=1.0, num_return_sequences=samples)
    else:
        sampling = dict(logits_processor=[FinalLine(tok, inputs.input_ids.shape[1])])
    ids = model.generate(
        input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
        max_new_tokens=LIMIT, do_sample=samples > 1, num_beams=1,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        repetition_penalty=1.0, **sampling,
    )
    return tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def predict(adapter, source, output):
    tok = tokenizer()
    model = load_model(adapter)
    rows = read_jsonl(source)[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            texts = generate(model, tok, [row["question"] for row in batch])
            for row, text in zip(batch, texts, strict=True):
                result = {"id": row["id"], "text": text, "answer": extract_answer(text)}
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predict(args.adapter, args.input, args.output)
