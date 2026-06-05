# 作业二：HMM 中文分词

本实验使用 `1998人民日报（分词）.txt` 训练 BMES 标注的 HMM 模型，然后在过滤
新闻集上进行分词评估。

目录说明：

```text
code/hmm_segmenter.py
results/results_hmm_filtered.json
```

在 `code/` 目录运行：

```powershell
..\..\..\venv\Scripts\python.exe hmm_segmenter.py
```

主要结果：HMM 的 F1 为 0.7588，是当前过滤新闻实验中传统方法里表现最好的一组。
