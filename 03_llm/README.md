# 作业三：大模型中文分词

本实验在过滤新闻集上评估三种大模型分词方式：

- Zero-shot：直接提示模型分词
- Few-shot：在提示词中加入少量分词示例
- Fine-tuned fixed：加载之前训练好的 `qwen_finetuned_fixed` LoRA 模型

目录说明：

```text
code/evaluate_llm_filtered_news.py
code/evaluate_finetuned_fixed_filtered.py
results/results_llm_zero_filtered_full.json
results/results_llm_few_filtered_full.json
results/results_llm_finetuned_fixed_filtered_full.json
notes/README.md
```

主要结果：

| 方法 | 样本数 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Zero-shot | 246 | 0.3637 | 0.3240 | 0.3373 |
| Few-shot | 246 | 0.6120 | 0.5815 | 0.5950 |
| Fine-tuned fixed | 246 | 0.6083 | 0.6449 | 0.6251 |

结论：few-shot 能显著改善 zero-shot；微调模型进一步提升召回率和整体 F1。
