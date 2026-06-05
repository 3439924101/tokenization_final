#!/usr/bin/env python3
"""Redone dictionary-based Chinese word segmentation experiment."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Metrics:
    precision: float
    recall: float
    f1: float
    avg_time: float
    speed: float


class Dictionary:
    def __init__(self, path: Path):
        self.words: set[str] = set()
        self.max_len = 1
        self.load(path)

    def load(self, path: Path) -> None:
        for encoding in ("utf-8", "gbk", "gb18030"):
            try:
                lines = path.read_text(encoding=encoding).splitlines()
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError("dictionary", b"", 0, 0, f"cannot decode {path}")

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            word = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
            if word and not word.startswith("@"):
                self.words.add(word)
                self.max_len = max(self.max_len, len(word))


class MaxMatcher:
    def __init__(self, dictionary: Dictionary):
        self.dictionary = dictionary

    def fmm(self, sentence: str) -> list[str]:
        result: list[str] = []
        i = 0
        while i < len(sentence):
            max_end = min(len(sentence), i + self.dictionary.max_len)
            chosen = sentence[i : i + 1]
            for end in range(max_end, i, -1):
                candidate = sentence[i:end]
                if candidate in self.dictionary.words:
                    chosen = candidate
                    break
            result.append(chosen)
            i += len(chosen)
        return result

    def rmm(self, sentence: str) -> list[str]:
        result: list[str] = []
        end = len(sentence)
        while end > 0:
            min_start = max(0, end - self.dictionary.max_len)
            chosen = sentence[end - 1 : end]
            for start in range(min_start, end):
                candidate = sentence[start:end]
                if candidate in self.dictionary.words:
                    chosen = candidate
                    break
            result.insert(0, chosen)
            end -= len(chosen)
        return result

    def bmm(self, sentence: str) -> list[str]:
        forward = self.fmm(sentence)
        backward = self.rmm(sentence)
        if len(forward) != len(backward):
            return forward if len(forward) < len(backward) else backward
        f_single = sum(1 for word in forward if len(word) == 1)
        b_single = sum(1 for word in backward if len(word) == 1)
        if f_single != b_single:
            return forward if f_single < b_single else backward
        return backward

    def segment(self, sentence: str, method: str) -> list[str]:
        if method == "fmm":
            return self.fmm(sentence)
        if method == "rmm":
            return self.rmm(sentence)
        if method == "bmm":
            return self.bmm(sentence)
        raise ValueError(f"unknown method: {method}")


def spans(words: list[str]) -> set[tuple[int, int]]:
    result = set()
    pos = 0
    for word in words:
        result.add((pos, pos + len(word)))
        pos += len(word)
    return result


def score(gold: list[str], pred: list[str]) -> tuple[float, float, float]:
    gold_spans = spans(gold)
    pred_spans = spans(pred)
    correct = len(gold_spans & pred_spans)
    precision = correct / len(pred_spans) if pred_spans else 0.0
    recall = correct / len(gold_spans) if gold_spans else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def load_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(matcher: MaxMatcher, sentences: list[str], gold_lines: list[str], method: str) -> tuple[Metrics, list[dict]]:
    total_p = total_r = total_f1 = total_time = 0.0
    samples: list[dict] = []

    for idx, (sentence, gold_line) in enumerate(zip(sentences, gold_lines)):
        gold = gold_line.split("/")
        start = time.perf_counter()
        pred = matcher.segment(sentence, method)
        elapsed = time.perf_counter() - start
        precision, recall, f1 = score(gold, pred)

        total_p += precision
        total_r += recall
        total_f1 += f1
        total_time += elapsed

        if idx < 10:
            samples.append(
                {
                    "sentence": sentence,
                    "gold": gold,
                    "predicted": pred,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )

    n = len(sentences)
    avg_time = total_time / n if n else 0.0
    metrics = Metrics(
        precision=total_p / n if n else 0.0,
        recall=total_r / n if n else 0.0,
        f1=total_f1 / n if n else 0.0,
        avg_time=avg_time,
        speed=1 / avg_time if avg_time else 0.0,
    )
    return metrics, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dict", default="../../resources/wordlist.Dic")
    parser.add_argument("--sentences", default="../../00_dataset/old_news_filtered_sentences.txt")
    parser.add_argument("--gold", default="../../00_dataset/old_news_filtered_jieba_gold.txt")
    parser.add_argument("--output", default="../results/results_max_matching_filtered.json")
    args = parser.parse_args()

    dictionary = Dictionary(Path(args.dict))
    matcher = MaxMatcher(dictionary)
    sentences = load_lines(Path(args.sentences))
    gold_lines = load_lines(Path(args.gold))
    if len(sentences) != len(gold_lines):
        raise ValueError("sentence and gold line counts do not match")

    final = {
        "dataset_size": len(sentences),
        "dictionary_size": len(dictionary.words),
        "max_word_length": dictionary.max_len,
        "methods": {},
    }

    for method in ("fmm", "rmm", "bmm"):
        metrics, samples = evaluate(matcher, sentences, gold_lines, method)
        final["methods"][method] = {
            **metrics.__dict__,
            "samples": samples,
        }
        print(
            f"{method.upper():<4} P={metrics.precision:.4f} "
            f"R={metrics.recall:.4f} F1={metrics.f1:.4f} "
            f"speed={metrics.speed:.1f} sent/s"
        )

    Path(args.output).write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
