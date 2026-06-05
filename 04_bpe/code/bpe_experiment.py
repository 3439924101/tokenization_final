#!/usr/bin/env python3
"""Redone BPE subword segmentation experiment."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path


class BPE:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.vocab: set[str] = set()
        self.merges: list[dict] = []

    def train(self, corpus: str) -> None:
        words = [tuple(word) for word in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+|[，。！？；：、]", corpus)]
        self.vocab = {char for word in words for char in word}
        if self.vocab_size <= len(self.vocab):
            print(
                f"target vocab {self.vocab_size} <= initial chars {len(self.vocab)}, "
                "no merge will be performed"
            )
            return

        while len(self.vocab) < self.vocab_size:
            pair_counts = Counter()
            for word in words:
                for idx in range(len(word) - 1):
                    pair_counts[(word[idx], word[idx + 1])] += 1
            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            new_token = "".join(best_pair)
            self.vocab.add(new_token)
            self.merges.append(
                {
                    "pair": list(best_pair),
                    "token": new_token,
                    "frequency": best_freq,
                    "step": len(self.merges) + 1,
                }
            )
            words = [merge_word(word, best_pair, new_token) for word in words]

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        pieces = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+|[，。！？；：、]", text)
        for piece in pieces:
            word = tuple(piece)
            for merge in self.merges:
                word = merge_word(word, tuple(merge["pair"]), merge["token"])
            tokens.extend(word)
        return tokens


def merge_word(word: tuple[str, ...], pair: tuple[str, str], token: str) -> tuple[str, ...]:
    merged: list[str] = []
    idx = 0
    while idx < len(word):
        if idx < len(word) - 1 and (word[idx], word[idx + 1]) == pair:
            merged.append(token)
            idx += 2
        else:
            merged.append(word[idx])
            idx += 1
    return tuple(merged)


def char_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))


def load_corpus(path: Path) -> str:
    return "\n".join(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="../../00_dataset/old_news_filtered_sentences.txt")
    parser.add_argument("--output", default="../results/results_bpe_filtered.json")
    parser.add_argument("--vocab-sizes", nargs="+", type=int, default=[1000, 2000, 3000, 5000])
    args = parser.parse_args()

    corpus = load_corpus(Path(args.corpus))
    test_lines = [line.strip() for line in Path(args.corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    test_samples = test_lines[:30]

    results = {
        "corpus_chars": char_count(corpus),
        "unique_chars": len(set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9，。！？；：、]", corpus))),
        "vocab_results": [],
    }

    for vocab_size in args.vocab_sizes:
        model = BPE(vocab_size)
        start = time.perf_counter()
        model.train(corpus)
        train_time = time.perf_counter() - start

        densities = []
        examples = []
        for sentence in test_samples:
            tokens = model.tokenize(sentence)
            density = char_count(sentence) / len(tokens) if tokens else 0.0
            densities.append(density)
            if len(examples) < 5:
                examples.append(
                    {
                        "sentence": sentence,
                        "tokens": tokens,
                        "density": density,
                    }
                )

        item = {
            "target_vocab_size": vocab_size,
            "actual_vocab_size": len(model.vocab),
            "merge_count": len(model.merges),
            "train_time": train_time,
            "avg_token_density": sum(densities) / len(densities) if densities else 0.0,
            "top_merges": model.merges[:20],
            "examples": examples,
        }
        results["vocab_results"].append(item)
        save_model(model, Path(f"../models/bpe_vocab_{vocab_size}"))
        print(
            f"BPE vocab={vocab_size:<5} actual={len(model.vocab):<5} "
            f"merges={len(model.merges):<5} density={item['avg_token_density']:.3f} "
            f"time={train_time:.2f}s"
        )

    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


def save_model(model: BPE, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "vocab.txt").write_text("\n".join(sorted(model.vocab)), encoding="utf-8")
    (directory / "merge_rules.json").write_text(
        json.dumps(model.merges, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
