#!/usr/bin/env python3
"""Build a cleaner evaluation subset from the original news corpus."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jieba


BLOCK_PATTERNS = [
    "责任编辑",
    "点击进入专题",
    "图片新闻",
    "新媒体实验室",
    "朋友圈47",
    "来源：",
]


def normalize(sentence: str) -> str:
    sentence = sentence.strip()
    sentence = sentence.replace("\u3000", "")
    sentence = re.sub(r"\s+", "", sentence)
    return sentence


def chinese_ratio(sentence: str) -> float:
    if not sentence:
        return 0.0
    chinese = sum(1 for ch in sentence if "\u4e00" <= ch <= "\u9fff")
    return chinese / len(sentence)


def digit_ratio(sentence: str) -> float:
    if not sentence:
        return 0.0
    digits = sum(ch.isdigit() for ch in sentence)
    return digits / len(sentence)


def punctuation_count(sentence: str) -> int:
    return sum(1 for ch in sentence if ch in "，。！？；：、,.!?;:（）()")


def keep(sentence: str, min_len: int, max_len: int) -> bool:
    if not min_len <= len(sentence) <= max_len:
        return False
    if any(pattern in sentence for pattern in BLOCK_PATTERNS):
        return False
    if chinese_ratio(sentence) < 0.82:
        return False
    if digit_ratio(sentence) > 0.10:
        return False
    if punctuation_count(sentence) < 1:
        return False
    # Filter title chains: many old corpus rows are several headlines glued
    # together without punctuation boundaries.
    if len(sentence) > 55 and punctuation_count(sentence) <= 1:
        return False
    if re.search(r"[A-Za-z]{4,}", sentence):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../../cleaned_news_corpus.txt")
    parser.add_argument("--sentences", default="old_news_filtered_sentences.txt")
    parser.add_argument("--gold", default="old_news_filtered_jieba_gold.txt")
    parser.add_argument("--manifest", default="old_news_filtered_manifest.json")
    parser.add_argument("--min-len", type=int, default=35)
    parser.add_argument("--max-len", type=int, default=110)
    args = parser.parse_args()

    raw_lines = [normalize(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines()]
    raw_lines = [line for line in raw_lines if line]
    filtered = []
    seen = set()
    for line in raw_lines:
        if keep(line, args.min_len, args.max_len) and line not in seen:
            filtered.append(line)
            seen.add(line)

    Path(args.sentences).write_text("\n".join(filtered) + "\n", encoding="utf-8")
    Path(args.gold).write_text(
        "\n".join("/".join(jieba.cut(line, cut_all=False)) for line in filtered) + "\n",
        encoding="utf-8",
    )

    lengths = [len(line) for line in filtered]
    manifest = {
        "source": "filtered subset of original cleaned_news_corpus.txt",
        "raw_sentences": len(raw_lines),
        "filtered_sentences": len(filtered),
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "avg_length": sum(lengths) / len(lengths) if lengths else 0,
        "filter_rules": {
            "min_len": args.min_len,
            "max_len": args.max_len,
            "min_chinese_ratio": 0.82,
            "max_digit_ratio": 0.10,
            "blocked_patterns": BLOCK_PATTERNS,
        },
    }
    Path(args.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

