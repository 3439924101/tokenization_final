# 过滤新闻数据说明

本目录是四个实验共用的数据目录。

| 文件 | 作用 |
|---|---|
| `build_filtered_old_news.py` | 从原始 `cleaned_news_corpus.txt` 构造过滤新闻集 |
| `old_news_filtered_sentences.txt` | 过滤后的 246 条新闻句子 |
| `old_news_filtered_jieba_gold.txt` | 与句子逐行对应的 jieba 分词 gold |
| `old_news_filtered_manifest.json` | 过滤规则和数据统计 |
| `old_news_filtered_short_*` | 早期短样本测试文件，正式汇报可不使用 |

正式实验统一使用 `old_news_filtered_sentences.txt` 和
`old_news_filtered_jieba_gold.txt`。
