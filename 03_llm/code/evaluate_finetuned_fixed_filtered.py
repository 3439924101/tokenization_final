#!/usr/bin/env python3
"""Evaluate the existing qwen_finetuned_fixed LoRA adapter on filtered old news."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "Qwen/Qwen2.5-1.5B"


def unify_text_format(text: str) -> str:
    text = text.strip()
    mapping = {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "；": ";",
        "：": ":",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "、": ",",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }
    for old, new in mapping.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", "", text)


def load_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_gold_line(line: str) -> list[str]:
    words = [word for word in line.split("/") if word]
    return [unify_text_format(word) for word in words]


def prompt(sentence: str) -> str:
    return f"对以下中文句子进行分词。\n输入：{sentence}\n输出："


def clean_output(text: str) -> str:
    for marker in ("输出：", "输出:", "分词结果：", "分词结果:"):
        if marker in text:
            text = text.split(marker)[-1]
    text = text.strip().splitlines()[0].strip() if text.strip() else ""
    text = text.replace("｜", "/").replace("|", "/")
    text = unify_text_format(text)
    text = re.sub(r"[^/\u4e00-\u9fffA-Za-z0-9,.!?;:()\\-\\[\\]'\\\"]", "", text)
    text = re.sub(r"/+", "/", text).strip("/")
    return text


def spans(words: list[str]) -> set[tuple[int, int]]:
    result = set()
    pos = 0
    for word in words:
        result.add((pos, pos + len(word)))
        pos += len(word)
    return result


def calculate_metrics(gold: list[str], predicted: list[str]) -> tuple[float, float, float]:
    gold_spans = spans(gold)
    pred_spans = spans(predicted)
    correct = len(gold_spans & pred_spans)
    precision = correct / len(pred_spans) if pred_spans else 0.0
    recall = correct / len(gold_spans) if gold_spans else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def generate(model, tokenizer, sentence: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt(sentence), return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
    return tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="../../models/qwen_finetuned_fixed")
    parser.add_argument("--sentences", default="../../00_dataset/old_news_filtered_sentences.txt")
    parser.add_argument("--gold", default="../../00_dataset/old_news_filtered_jieba_gold.txt")
    parser.add_argument("--output", default="../results/results_llm_finetuned_fixed_filtered_full.json")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    args = parser.parse_args()

    sentences = [unify_text_format(line) for line in load_lines(Path(args.sentences))]
    gold_lines = [normalize_gold_line(line) for line in load_lines(Path(args.gold))]
    if args.max_samples > 0:
        sentences = sentences[: args.max_samples]
        gold_lines = gold_lines[: args.max_samples]
    if len(sentences) != len(gold_lines):
        raise ValueError("sentence and gold counts do not match")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.eval()

    total_p = total_r = total_f1 = total_time = 0.0
    samples = []
    for idx, (sentence, gold) in enumerate(tqdm(list(zip(sentences, gold_lines)), desc="finetuned-fixed")):
        start = time.perf_counter()
        raw = generate(model, tokenizer, sentence, args.max_new_tokens)
        elapsed = time.perf_counter() - start
        cleaned = clean_output(raw)
        predicted = [word for word in cleaned.split("/") if word]
        precision, recall, f1 = calculate_metrics(gold, predicted)
        total_p += precision
        total_r += recall
        total_f1 += f1
        total_time += elapsed
        if idx < 20:
            samples.append(
                {
                    "sentence": sentence,
                    "gold": gold,
                    "raw_output": raw,
                    "cleaned_output": cleaned,
                    "predicted": predicted,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "time": elapsed,
                }
            )

    n = len(sentences)
    avg_time = total_time / n if n else 0.0
    result = {
        "method": "finetuned_fixed",
        "base_model": BASE_MODEL,
        "adapter": args.adapter,
        "test_sentences": n,
        "precision": total_p / n if n else 0.0,
        "recall": total_r / n if n else 0.0,
        "f1": total_f1 / n if n else 0.0,
        "avg_time_per_sentence": avg_time,
        "speed": 1 / avg_time if avg_time else 0.0,
        "total_time": total_time,
        "sample_results": samples,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"finetuned_fixed P={result['precision']:.4f} R={result['recall']:.4f} "
        f"F1={result['f1']:.4f} speed={result['speed']:.3f} sent/s"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
