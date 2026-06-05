# 过滤新闻文本中文分词综合实验

本仓库保存一套完整的中文分词综合实验。实验流程为：

1. 爬取并清洗新闻文本；
2. 过滤来源栏、网页噪声、过短/过长文本、中文比例过低文本等异常样本；
3. 使用过滤后的 246 条新闻文本作为统一测试集；
4. 分别完成最大匹配、HMM、大语言模型分词和 BPE 子词分词实验；
5. 汇总实验结果并撰写综合论文。

## 目录结构

```text
00_dataset/             过滤后的新闻文本、jieba gold、过滤脚本和数据说明
01_max_matching/        正向/逆向/双向最大匹配实验
02_hmm/                 HMM 中文分词实验
03_llm/                 大模型 zero-shot、few-shot、微调模型评估实验
04_bpe/                 BPE 子词分词实验、词表和合并规则
resources/              词典和 HMM 训练语料
summary_results.json    过滤新闻文本后的核心实验结果
过滤新闻文本中文分词综合论文.docx
```

## 数据说明

- 原始清洗新闻文本：587 行
- 过滤后实验文本：246 行
- 平均文本长度：79.0 字符
- 参考标准：jieba 精确模式分词结果

过滤规则包括文本长度限制、中文字符比例限制、数字比例限制，以及来源栏、专题入口、图片新闻等网页噪声模式剔除。

## 核心结果

| 实验 | 方法 | Precision | Recall | F1 / Token密度 |
|---|---|---:|---:|---:|
| 最大匹配 | FMM | 0.6671 | 0.8060 | 0.7288 |
| 最大匹配 | RMM | 0.6668 | 0.8054 | 0.7284 |
| 最大匹配 | BMM | 0.6674 | 0.8059 | 0.7290 |
| HMM | HMM | 0.7407 | 0.7795 | 0.7588 |
| 大模型 | Zero-shot | 0.3637 | 0.3240 | 0.3373 |
| 大模型 | Few-shot | 0.6120 | 0.5815 | 0.5950 |
| 大模型 | Fine-tuned fixed | 0.6083 | 0.6449 | 0.6251 |
| BPE | vocab=1000 | - | - | 0.923 |
| BPE | vocab=2000 | - | - | 1.241 |
| BPE | vocab=3000 | - | - | 1.823 |
| BPE | vocab=5000 | - | - | 1.823 |

## 运行环境

建议使用 Python 3.10+。主要依赖见 `requirements.txt`。

传统分词和 BPE 实验可以直接运行。大模型实验需要本地已有 `Qwen/Qwen2.5-1.5B` 模型缓存；微调模型评估还需要提供 LoRA adapter 路径，可通过 `--adapter` 参数指定。

## 运行示例

```powershell
cd 01_max_matching\code
python max_matching.py

cd ..\..\02_hmm\code
python hmm_segmenter.py

cd ..\..\04_bpe\code
python bpe_experiment.py
```

大模型实验示例：

```powershell
cd 03_llm\code
python evaluate_llm_filtered_news.py --mode zero
python evaluate_llm_filtered_news.py --mode few
python evaluate_finetuned_fixed_filtered.py --adapter path\to\qwen_finetuned_fixed
```

