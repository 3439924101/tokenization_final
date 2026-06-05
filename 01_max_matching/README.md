# 作业一：最大匹配分词

本实验使用 `wordlist.Dic` 作为词典，在过滤新闻集上比较：

- FMM：正向最大匹配
- RMM：逆向最大匹配
- BMM：双向最大匹配

目录说明：

```text
code/max_matching.py
results/results_max_matching_filtered.json
```

在 `code/` 目录运行：

```powershell
..\..\..\venv\Scripts\python.exe max_matching.py
```

主要结果：BMM 的 F1 为 0.7290，略高于 FMM 和 RMM。
