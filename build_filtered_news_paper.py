from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "过滤新闻文本中文分词综合论文.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, bottom=80, start=120, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(widths):
            cell = row.cells[idx]
            cell.width = Inches(width)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(width * 1440)))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 18, 10),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "黑体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True


def add_title(doc: Document) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    run = title.add_run("基于过滤新闻语料的中文分词综合实验研究")
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    run.font.size = Pt(22)
    run.font.bold = True

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(18)
    run = meta.add_run("25302370    陈槿逸")
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(11)


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.space_after = Pt(4)


def add_table(doc: Document, headers, rows, widths) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], "F4F6F9")
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        for p in hdr[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i != 0 else WD_ALIGN_PARAGRAPH.LEFT
    set_table_width(table, widths)
    doc.add_paragraph()


def add_section_break(doc: Document) -> None:
    doc.add_section(WD_SECTION.CONTINUOUS)


def build() -> None:
    summary = json.loads((ROOT / "summary_results.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "00_dataset" / "old_news_filtered_manifest.json").read_text(encoding="utf-8"))

    doc = Document()
    style_document(doc)
    add_title(doc)

    doc.add_heading("摘要", level=1)
    add_para(
        doc,
        "中文文本中缺少天然的词边界，分词质量直接影响信息检索、文本分类、情感分析和大语言模型输入表示等下游任务。"
        "本文围绕新闻文本中文分词任务，首先通过爬虫采集新闻语料，并对采集结果进行清洗、长度控制、中文字符比例筛选、"
        "数字比例过滤和噪声模式剔除，最终构建包含246条过滤新闻文本的实验数据集。随后在统一数据集和统一评价标准下，"
        "分别实现并评估基于词典的正向、逆向、双向最大匹配算法，基于BMES标注的隐马尔可夫模型，大语言模型的零样本提示、"
        "少样本提示与微调模型分词方法，以及基于字节对编码的BPE子词分词方法。实验结果表明，在以jieba精确模式作为参考"
        "标准的词级评估中，HMM方法取得最高F1值0.7588，双向最大匹配取得F1值0.7290；大语言模型中，微调模型取得F1值0.6251，"
        "优于零样本和少样本提示。BPE实验显示，随着词表规模扩大，合并规则数量增加，平均Token密度由0.923提升至1.823，"
        "说明BPE能够从无标注语料中自动学习高频子词片段。"
    )
    add_para(doc, "关键词：中文分词；新闻语料；最大匹配；隐马尔可夫模型；大语言模型；BPE")

    doc.add_heading("1. 引言", level=1)
    add_para(
        doc,
        "中文书面语通常不使用空格标记词语边界，因此中文分词是中文自然语言处理中的基础任务。"
        "不同分词方法体现了不同的建模思想：词典匹配方法强调人工词表与贪心规则，统计模型通过语料学习字与词边界之间的概率关系，"
        "大语言模型依赖上下文理解和指令跟随能力，而BPE等子词方法则关注从语料中自动构建可复用的子词单元。"
    )
    add_para(
        doc,
        "新闻文本具有题材正式、命名实体较多、句式较长等特点，适合检验不同分词方法在真实文本上的表现。"
        "但网络新闻语料在采集后往往包含来源栏、专题入口、图片新闻提示、混入数字和格式噪声等内容。"
        "如果直接用于实验，评价结果容易受到非正文噪声影响。因此，本文将数据清洗与过滤作为实验流程的重要环节，"
        "在获得相对规整的新闻正文后再进行分词实验。"
    )
    add_para(
        doc,
        "本文的研究目标包括三点：第一，在同一份过滤新闻文本上实现并比较多类分词方法；第二，分析传统方法和大语言模型在分词任务中的"
        "精度、效率和适用场景；第三，通过BPE实验观察不同词表大小对中文子词切分效果的影响。"
    )

    doc.add_heading("2. 相关工作", level=1)
    add_para(
        doc,
        "基于词典的最大匹配方法是中文分词中最直观的规则方法。其核心思想是依赖词典，从句子一端开始选择能够匹配的最长词语。"
        "正向最大匹配从左至右扫描，逆向最大匹配从右至左扫描，双向最大匹配则综合两者结果进行选择。该类方法速度快、实现简单，"
        "但对词典覆盖率依赖较强，面对未登录词和复杂歧义结构时容易产生错误。"
    )
    add_para(
        doc,
        "隐马尔可夫模型将中文分词转化为序列标注问题，常用B、M、E、S四种状态分别表示词首、词中、词尾和单字成词。"
        "模型通过训练语料统计初始概率、转移概率和发射概率，并使用维特比算法寻找最可能的状态序列。"
        "与纯词典方法相比，HMM能够在一定程度上识别训练语料中未直接出现的词边界。"
    )
    add_para(
        doc,
        "大语言模型具备较强的上下文理解和指令跟随能力，可以通过提示词直接执行分词任务，也可以通过少样本示例或微调提升输出格式和边界判断能力。"
        "但分词是一项边界要求严格的结构化任务，大模型输出可能受到格式不稳定、解释性文本混入和推理成本较高等因素影响。"
    )
    add_para(
        doc,
        "BPE是一种典型的子词分词方法。它从字符级表示开始，反复合并语料中出现频率最高的相邻符号对，逐步形成更大的子词单元。"
        "BPE不以传统词边界为唯一目标，而是通过词表规模和合并规则控制文本表示的颗粒度，因此更适合从词表压缩和未登录词表示角度进行分析。"
    )

    doc.add_heading("3. 数据采集与预处理", level=1)
    add_para(
        doc,
        "实验语料来自新闻网页采集结果。爬取完成后，首先对文本进行基础清洗，包括去除空行、统一部分标点、保留正文行并按行存储。"
        "随后进一步过滤明显不适合作为分词评价样本的文本，例如来源说明、责任编辑字段、专题入口提示、图片新闻提示和中文正文比例过低的行。"
        "过滤后的语料每行对应一个新闻句段，既保留了新闻文本中的命名实体和正式表达，也降低了网页噪声对分词评价的干扰。"
    )
    data_rows = [
        ["原始采集清洗后行数", manifest["raw_sentences"]],
        ["过滤后实验行数", manifest["filtered_sentences"]],
        ["最短文本长度", manifest["min_length"]],
        ["最长文本长度", manifest["max_length"]],
        ["平均文本长度", manifest["avg_length"]],
        ["参考分词标准", "jieba精确模式"],
    ]
    add_table(doc, ["项目", "数值"], data_rows, [2.6, 3.9])
    add_para(
        doc,
        "过滤规则主要包括：文本长度控制在35至110字符之间，中文字符比例不低于0.82，数字比例不高于0.10，"
        "并剔除包含网页栏目或来源噪声特征的文本。通过这些规则，实验数据集从587条采集清洗文本中保留246条较规整的新闻正文。"
    )

    doc.add_heading("4. 实验方法", level=1)
    doc.add_heading("4.1 最大匹配算法", level=2)
    add_para(
        doc,
        "最大匹配实验使用给定词典wordlist.Dic。正向最大匹配从句首开始，在当前位置尽可能选择词典中最长的匹配词；"
        "逆向最大匹配从句尾反向执行相同策略；双向最大匹配同时得到正向和逆向结果，并优先选择词数更少、单字词更少的切分结果。"
        "评价时将预测分词和参考分词转换为字符区间集合，按区间完全匹配计算精确率、召回率和F1值。"
    )
    doc.add_heading("4.2 HMM分词模型", level=2)
    add_para(
        doc,
        "HMM实验使用1998人民日报分词语料作为训练数据。程序先将已分词语料转换为BMES标注序列，再统计初始概率、状态转移概率和字发射概率。"
        "对于测试句子，模型通过维特比算法求解最优状态序列，并根据BMES规则还原分词结果。为避免零概率问题，训练过程中对概率估计进行了平滑处理。"
    )
    doc.add_heading("4.3 大语言模型分词", level=2)
    add_para(
        doc,
        "大语言模型实验选用Qwen2.5-1.5B作为基础模型，比较三种设置。零样本提示只给出分词指令和输出格式要求；"
        "少样本提示在指令中加入若干分词示例，引导模型学习输出风格；微调模型则加载基于分词语料训练得到的LoRA适配器。"
        "三种设置均要求模型使用斜杠分隔词语，并在后处理中清除额外解释文本。"
    )
    doc.add_heading("4.4 BPE子词分词", level=2)
    add_para(
        doc,
        "BPE实验从字符级切分开始训练词表。每轮统计当前语料中相邻符号对的频次，选择最高频符号对合并为新token，"
        "直到达到目标词表大小或不存在足够频繁的可合并符号对。本文分别设置1000、2000、3000和5000四种目标词表大小，"
        "记录实际词表大小、合并规则数量和平均Token密度。"
    )

    doc.add_heading("5. 评价指标", level=1)
    add_para(
        doc,
        "对于最大匹配、HMM和大语言模型三类词级分词方法，本文采用精确率、召回率和F1值进行评价。"
        "设预测分词边界集合为P，参考分词边界集合为G，则精确率为正确预测边界数占预测边界数的比例，"
        "召回率为正确预测边界数占参考边界数的比例，F1值为二者的调和平均。"
    )
    add_para(
        doc,
        "BPE实验不直接使用P、R、F1评价，因为BPE目标是子词表示而非完全复现词级边界。本文采用Token密度进行分析，"
        "即原始字符数除以BPE切分后的token数。Token密度越高，说明平均每个token承载的字符越多，词表压缩能力越强。"
    )

    doc.add_heading("6. 实验结果与分析", level=1)
    doc.add_heading("6.1 词级分词结果", level=2)
    fr = summary["filtered_news_results"]
    rows = [
        ["FMM", f"{fr['fmm']['precision']:.4f}", f"{fr['fmm']['recall']:.4f}", f"{fr['fmm']['f1']:.4f}", f"{fr['fmm']['speed_sent_per_sec']:.1f}"],
        ["RMM", f"{fr['rmm']['precision']:.4f}", f"{fr['rmm']['recall']:.4f}", f"{fr['rmm']['f1']:.4f}", f"{fr['rmm']['speed_sent_per_sec']:.1f}"],
        ["BMM", f"{fr['bmm']['precision']:.4f}", f"{fr['bmm']['recall']:.4f}", f"{fr['bmm']['f1']:.4f}", f"{fr['bmm']['speed_sent_per_sec']:.1f}"],
        ["HMM", f"{fr['hmm']['precision']:.4f}", f"{fr['hmm']['recall']:.4f}", f"{fr['hmm']['f1']:.4f}", f"{fr['hmm']['speed_sent_per_sec']:.1f}"],
        ["LLM Zero-shot", f"{fr['llm_zero_shot']['precision']:.4f}", f"{fr['llm_zero_shot']['recall']:.4f}", f"{fr['llm_zero_shot']['f1']:.4f}", f"{fr['llm_zero_shot']['speed_sent_per_sec']:.3f}"],
        ["LLM Few-shot", f"{fr['llm_few_shot']['precision']:.4f}", f"{fr['llm_few_shot']['recall']:.4f}", f"{fr['llm_few_shot']['f1']:.4f}", f"{fr['llm_few_shot']['speed_sent_per_sec']:.3f}"],
        ["LLM Fine-tuned", f"{fr['llm_finetuned_fixed']['precision']:.4f}", f"{fr['llm_finetuned_fixed']['recall']:.4f}", f"{fr['llm_finetuned_fixed']['f1']:.4f}", f"{fr['llm_finetuned_fixed']['speed_sent_per_sec']:.3f}"],
    ]
    add_table(doc, ["方法", "Precision", "Recall", "F1", "速度(句/秒)"], rows, [1.65, 1.2, 1.2, 1.2, 1.45])
    add_para(
        doc,
        "从结果可以看出，HMM模型在过滤新闻数据集上取得最高的词级F1值0.7588。其原因在于HMM能够利用训练语料中的字符状态统计，"
        "在面对新闻文本中的专有名词和较长句式时，比单纯依赖词典的贪心匹配更具上下文建模能力。"
        "最大匹配三种方法的F1值接近，其中BMM略高，说明双向策略能够在部分歧义场景中做出更稳健的选择。"
    )
    add_para(
        doc,
        "大语言模型实验中，零样本提示的F1值为0.3373，表现较弱，主要问题是输出边界不稳定以及对严格分隔格式的遵循不足。"
        "加入示例后的少样本提示将F1提升至0.5950，说明示例能够有效约束模型输出。微调模型进一步取得0.6251的F1值，"
        "尤其召回率达到0.6449，表明针对分词格式和边界模式的训练能提升模型对词边界的覆盖能力。"
    )
    add_para(
        doc,
        "在效率方面，最大匹配方法速度最高，适合对时延要求严格的场景；HMM速度低于最大匹配，但仍处于高效范围；"
        "大语言模型推理速度明显较低，更适合教学验证、复杂语义辅助或对实时性要求不高的场景。"
    )

    doc.add_heading("6.2 BPE子词实验结果", level=2)
    bpe = summary["bpe_filtered_news_results"]
    bpe_rows = []
    for key in ["vocab_1000", "vocab_2000", "vocab_3000", "vocab_5000"]:
        size = key.split("_")[1]
        item = bpe[key]
        bpe_rows.append([size, item["actual_vocab"], item["merges"], f"{item['avg_token_density']:.3f}"])
    add_table(doc, ["目标词表", "实际词表", "合并次数", "平均Token密度"], bpe_rows, [1.5, 1.5, 1.5, 2.5])
    add_para(
        doc,
        "BPE实验显示，当目标词表为1000时，由于初始字符集合已有1547个符号，目标词表小于初始集合规模，因此无法执行合并。"
        "当目标词表提升到2000后，模型产生453条合并规则，Token密度提升至1.241。继续增大词表到3000和5000时，"
        "Token密度均达到1.823，说明语料中的高频片段已经被较充分地合并，继续增大目标词表带来的边际收益下降。"
    )
    add_para(
        doc,
        "与词级分词不同，BPE学习到的是高频子词片段，部分片段可能对应完整词，也可能只是词的一部分。"
        "这类方法的优势在于可以用有限词表表示大量文本，对未登录词具有较强的组合表达能力，因此更适合作为预训练模型词表构建方法。"
    )

    doc.add_heading("7. 误差与讨论", level=1)
    add_para(
        doc,
        "词典匹配方法的主要误差来自词典覆盖不足和局部贪心策略。新闻文本中常出现国家、机构、人名、地名和专业术语，"
        "如果词典中没有完整词条，最大匹配容易将其拆成多个短词。双向最大匹配可以缓解部分歧义，但无法从根本上解决未登录词问题。"
    )
    add_para(
        doc,
        "HMM的优势在于能根据字符状态序列进行整体推断，但其性能仍依赖训练语料。训练语料和测试新闻在时代、领域和编码形式上存在差异时，"
        "模型对新实体和特殊表达的判断仍可能出现偏差。"
    )
    add_para(
        doc,
        "大语言模型能够理解上下文，但分词任务要求输出边界严格稳定。实验表明，提示词和示例对模型表现影响较大，"
        "微调可以改善格式和边界判断，但推理成本仍明显高于传统算法。对于工程应用而言，大模型更适合与规则或统计方法结合，"
        "用于疑难样本校正、未登录词辅助识别或小规模高价值文本处理。"
    )
    add_para(
        doc,
        "数据预处理对分词实验具有重要意义。本文在采集新闻后进行长度、字符比例和噪声模式过滤，使评估样本更接近正文语料。"
        "这有助于减少网页结构噪声对算法评价的干扰，使结果更能反映分词方法本身的能力。"
    )

    doc.add_heading("8. 结论", level=1)
    add_para(
        doc,
        "本文基于过滤后的新闻文本完成了四类中文分词实验。实验结果表明，在词级分词任务中，HMM取得最高F1值，"
        "最大匹配算法具有最高效率且实现简单，大语言模型通过少样本提示和微调可以显著优于零样本设置，但仍存在推理速度慢和格式稳定性不足的问题。"
        "BPE实验则从子词角度展示了词表构建过程，验证了词表规模和合并规则对Token密度的影响。"
    )
    add_para(
        doc,
        "综合来看，不同方法适合不同场景：最大匹配适合高速基础处理，HMM适合在有限标注语料下进行较稳健的词边界预测，"
        "大语言模型适合探索语义增强和小规模复杂样本处理，BPE则适合作为现代预训练模型的词表构建工具。"
        "本实验说明，在中文分词任务中，合理的数据清洗、统一的评价标准和面向方法特点的指标设计同样重要。"
    )

    doc.add_heading("参考文献", level=1)
    refs = [
        "Rabiner L. R. A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition. Proceedings of the IEEE, 1989.",
        "Sproat R., Shih C., Gale W., Chang N. A Stochastic Finite-State Word-Segmentation Algorithm for Chinese. Computational Linguistics, 1996.",
        "Sennrich R., Haddow B., Birch A. Neural Machine Translation of Rare Words with Subword Units. ACL, 2016.",
        "Vaswani A. et al. Attention Is All You Need. NeurIPS, 2017.",
        "jieba中文分词项目文档与开源实现。",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.left_indent = Cm(0.74)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
