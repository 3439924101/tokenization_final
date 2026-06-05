#!/usr/bin/env python3
"""Evaluate Qwen2.5-1.5B on the redone Chinese segmentation dataset."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


MODEL_NAME = "Qwen/Qwen2.5-1.5B"


FEW_SHOT_EXAMPLES = [
    ("自然语言处理是人工智能的重要方向", "自然语言/处理/是/人工智能/的/重要/方向"),
    ("北京大学生前来应聘", "北京/大学生/前来/应聘"),
    ("新能源汽车市场快速发展", "新能源/汽车/市场/快速/发展"),
]


def zero_shot_prompt(sentence: str) -> str:
    return f"""你是一个中文分词工具。请严格按要求输出：
1. 将输入句子切分成词语。
2. 词语之间只使用单个斜杠 / 分隔。
3. 不要输出解释、编号、空格、引号或其他内容。

输入：{sentence}
分词结果："""


def few_shot_prompt(sentence: str) -> str:
    examples = "\n".join(f"输入：{src}\n分词结果：{tgt}" for src, tgt in FEW_SHOT_EXAMPLES)
    return f"""你是一个中文分词工具。请学习示例格式，只输出斜杠分隔的分词结果。

{examples}

输入：{sentence}
分词结果："""


def finetuned_prompt(sentence: str) -> str:
    return f"请对以下中文句子进行分词，词语之间用斜杠'/'分隔。\n输入：{sentence}\n输出："


def load_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def clean_prediction(text: str) -> str:
    markers = ["分词结果：", "分词结果:", "输出：", "输出:"]
    for marker in markers:
        if marker in text:
            text = text.split(marker)[-1]
    text = text.strip().splitlines()[0].strip() if text.strip() else ""
    text = text.replace(" ", "").replace("｜", "/").replace("|", "/").replace("、", "/")
    text = re.sub(r"^[：:]+", "", text)
    text = re.sub(r"[^/\u4e00-\u9fffA-Za-z0-9，。！？；：、（）《》“”‘’.,!?;:()\\-]", "", text)
    text = re.sub(r"/+", "/", text).strip("/")
    return text


class StopAfterAnswer(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if input_ids.shape[-1] <= self.prompt_len:
            return False
        generated = self.tokenizer.decode(input_ids[0, self.prompt_len :], skip_special_tokens=True)
        return "\n" in generated or "输入：" in generated or "输入:" in generated


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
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
            repetition_penalty=1.05,
            stopping_criteria=StoppingCriteriaList([StopAfterAnswer(tokenizer, prompt_len)]),
        )
    new_tokens = outputs[0][prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zero", "few", "finetuned"], required=True)
    parser.add_argument("--sentences", default="../../00_dataset/old_news_filtered_sentences.txt")
    parser.add_argument("--gold", default="../../00_dataset/old_news_filtered_jieba_gold.txt")
    parser.add_argument("--adapter", default="qwen_lora_redo")
    parser.add_argument("--output")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    args = parser.parse_args()

    sentences = load_lines(Path(args.sentences))
    gold_lines = load_lines(Path(args.gold))
    if args.max_samples > 0:
        sentences = sentences[: args.max_samples]
        gold_lines = gold_lines[: args.max_samples]
    if len(sentences) != len(gold_lines):
        raise ValueError("sentence and gold counts do not match")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    if args.mode == "finetuned":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompt_fn = {
        "zero": zero_shot_prompt,
        "few": few_shot_prompt,
        "finetuned": finetuned_prompt,
    }[args.mode]

    total_p = total_r = total_f1 = total_time = 0.0
    samples = []
    for idx, (sentence, gold_line) in enumerate(tqdm(list(zip(sentences, gold_lines)), desc=args.mode)):
        gold = gold_line.split("/")
        start = time.perf_counter()
        raw = generate(model, tokenizer, prompt_fn(sentence), args.max_new_tokens)
        elapsed = time.perf_counter() - start
        pred_text = clean_prediction(raw)
        predicted = [word for word in pred_text.split("/") if word]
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
                    "cleaned_output": pred_text,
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
        "method": args.mode,
        "model": MODEL_NAME,
        "test_sentences": n,
        "precision": total_p / n if n else 0.0,
        "recall": total_r / n if n else 0.0,
        "f1": total_f1 / n if n else 0.0,
        "avg_time_per_sentence": avg_time,
        "speed": 1 / avg_time if avg_time else 0.0,
        "total_time": total_time,
        "sample_results": samples,
    }
    output = args.output or f"../results/results_llm_{args.mode}_filtered_full.json"
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"{args.mode} P={result['precision']:.4f} R={result['recall']:.4f} "
        f"F1={result['f1']:.4f} speed={result['speed']:.3f} sent/s"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
