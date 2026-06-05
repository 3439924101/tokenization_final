#!/usr/bin/env python3
"""Redone HMM Chinese word segmentation experiment."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path


STATES = ("B", "M", "E", "S")
LEGAL_TRANSITIONS = {
    "B": ("M", "E"),
    "M": ("M", "E"),
    "E": ("B", "S"),
    "S": ("B", "S"),
}


class HMMSegmenter:
    def __init__(self, smoothing: float = 1e-8):
        self.smoothing = smoothing
        self.init_counts = Counter()
        self.trans_counts: dict[str, Counter] = {state: Counter() for state in STATES}
        self.emit_counts: dict[str, Counter] = {state: Counter() for state in STATES}
        self.state_counts = Counter()
        self.char_set: set[str] = set()
        self.init_log: dict[str, float] = {}
        self.trans_log: dict[str, dict[str, float]] = {}
        self.emit_log: dict[str, dict[str, float]] = {}
        self.oov_log: dict[str, float] = {}

    def train(self, corpus_path: Path) -> None:
        lines = read_text_lines(corpus_path)
        sentence_count = 0
        for line in lines:
            words = [word for word in line.strip().split() if word]
            if not words:
                continue
            pairs = words_to_bmes(words)
            if not pairs:
                continue

            sentence_count += 1
            self.init_counts[pairs[0][1]] += 1
            prev_state = None
            for char, state in pairs:
                self.emit_counts[state][char] += 1
                self.state_counts[state] += 1
                self.char_set.add(char)
                if prev_state is not None:
                    self.trans_counts[prev_state][state] += 1
                prev_state = state

        if sentence_count == 0:
            raise ValueError("empty HMM training corpus")
        self._calculate_logs(sentence_count)

    def _calculate_logs(self, sentence_count: int) -> None:
        for state in STATES:
            prob = (self.init_counts[state] + self.smoothing) / (
                sentence_count + len(STATES) * self.smoothing
            )
            self.init_log[state] = math.log(prob)

        for prev in STATES:
            self.trans_log[prev] = {}
            allowed = LEGAL_TRANSITIONS[prev]
            total = sum(self.trans_counts[prev][state] for state in allowed)
            for state in STATES:
                if state not in allowed:
                    self.trans_log[prev][state] = -1e12
                    continue
                prob = (self.trans_counts[prev][state] + self.smoothing) / (
                    total + len(allowed) * self.smoothing
                )
                self.trans_log[prev][state] = math.log(prob)

        vocab_size = max(len(self.char_set), 1)
        for state in STATES:
            self.emit_log[state] = {}
            total = self.state_counts[state]
            denominator = total + vocab_size * self.smoothing
            self.oov_log[state] = math.log(self.smoothing / denominator)
            for char in self.char_set:
                prob = (self.emit_counts[state][char] + self.smoothing) / denominator
                self.emit_log[state][char] = math.log(prob)

    def segment(self, sentence: str) -> list[str]:
        if not sentence:
            return []
        path = self._viterbi(sentence)
        return states_to_words(sentence, path)

    def _emit(self, state: str, char: str) -> float:
        return self.emit_log[state].get(char, self.oov_log[state])

    def _viterbi(self, sentence: str) -> list[str]:
        dp: list[dict[str, float]] = []
        back: list[dict[str, str]] = []

        first = sentence[0]
        dp.append({state: self.init_log[state] + self._emit(state, first) for state in STATES})
        back.append({})

        for idx in range(1, len(sentence)):
            char = sentence[idx]
            current: dict[str, float] = {}
            current_back: dict[str, str] = {}
            for state in STATES:
                best_prev = None
                best_score = -1e18
                for prev in STATES:
                    score = dp[idx - 1][prev] + self.trans_log[prev][state] + self._emit(state, char)
                    if score > best_score:
                        best_score = score
                        best_prev = prev
                current[state] = best_score
                current_back[state] = best_prev or "S"
            dp.append(current)
            back.append(current_back)

        final_state = max(("E", "S"), key=lambda state: dp[-1][state])
        states = [final_state]
        for idx in range(len(sentence) - 1, 0, -1):
            states.append(back[idx][states[-1]])
        states.reverse()
        return states


def read_text_lines(path: Path) -> list[str]:
    for encoding in ("utf-8", "gbk", "gb18030"):
        try:
            return path.read_text(encoding=encoding).splitlines()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("corpus", b"", 0, 0, f"cannot decode {path}")


def words_to_bmes(words: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for word in words:
        if len(word) == 1:
            pairs.append((word, "S"))
        else:
            pairs.append((word[0], "B"))
            for char in word[1:-1]:
                pairs.append((char, "M"))
            pairs.append((word[-1], "E"))
    return pairs


def states_to_words(sentence: str, states: list[str]) -> list[str]:
    words: list[str] = []
    current = ""
    for char, state in zip(sentence, states):
        if state == "S":
            if current:
                words.append(current)
                current = ""
            words.append(char)
        elif state == "B":
            if current:
                words.append(current)
            current = char
        elif state == "M":
            current += char
        elif state == "E":
            current += char
            words.append(current)
            current = ""
    if current:
        words.append(current)
    return words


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


def load_clean_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="../../resources/1998人民日报（分词）.txt")
    parser.add_argument("--sentences", default="../../00_dataset/old_news_filtered_sentences.txt")
    parser.add_argument("--gold", default="../../00_dataset/old_news_filtered_jieba_gold.txt")
    parser.add_argument("--output", default="../results/results_hmm_filtered.json")
    args = parser.parse_args()

    model = HMMSegmenter()
    start_train = time.perf_counter()
    model.train(Path(args.train))
    train_time = time.perf_counter() - start_train

    sentences = load_clean_lines(Path(args.sentences))
    gold_lines = load_clean_lines(Path(args.gold))
    if len(sentences) != len(gold_lines):
        raise ValueError("sentence and gold line counts do not match")

    total_p = total_r = total_f1 = total_time = 0.0
    samples = []
    for idx, (sentence, gold_line) in enumerate(zip(sentences, gold_lines)):
        gold = gold_line.split("/")
        start = time.perf_counter()
        pred = model.segment(sentence)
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
    result = {
        "dataset_size": n,
        "train_time": train_time,
        "states": list(STATES),
        "char_count": len(model.char_set),
        "precision": total_p / n if n else 0.0,
        "recall": total_r / n if n else 0.0,
        "f1": total_f1 / n if n else 0.0,
        "avg_time": avg_time,
        "speed": 1 / avg_time if avg_time else 0.0,
        "samples": samples,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"HMM P={result['precision']:.4f} R={result['recall']:.4f} "
        f"F1={result['f1']:.4f} speed={result['speed']:.1f} sent/s"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
