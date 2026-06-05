# 作业四：BPE 子词分词综合实验

本实验在过滤新闻集上实现 BPE 算法，比较不同目标词表大小下的合并规则和
Token 密度。

目录说明：

```text
code/bpe_experiment.py
results/results_bpe_filtered.json
models/bpe_vocab_1000/
models/bpe_vocab_2000/
models/bpe_vocab_3000/
models/bpe_vocab_5000/
```

在 `code/` 目录运行：

```powershell
..\..\..\venv\Scripts\python.exe bpe_experiment.py
```

主要结果：

| 目标词表 | 实际词表 | 合并次数 | 平均 Token 密度 |
|---:|---:|---:|---:|
| 1000 | 1547 | 0 | 0.923 |
| 2000 | 2000 | 453 | 1.241 |
| 3000 | 3000 | 1453 | 1.823 |
| 5000 | 3536 | 1989 | 1.823 |

BPE 属于子词切分实验，不直接和 FMM/HMM 的 P、R、F1 比较。Token 密度越高，
说明切分后 token 数越少，单个 token 承载的信息越多。
