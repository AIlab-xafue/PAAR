from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "鲁文斌-小论文v2.0.docx"
OUT_PAPER = ROOT / "王雷鸣-小论文重构终稿.docx"
OUT_FIGS = ROOT / "王雷鸣-小论文图表说明与生成提示词.docx"
OUT_NOTE = ROOT / "本次重构说明.txt"


def set_run_font(run, size=9, east_asia="宋体", latin="Times New Roman", bold=None, italic=None):
    run.font.name = latin
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:cs"), latin)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=80, bottom=80, end=80):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="7F7F7F", size="4"):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        elem = borders.find(qn(tag))
        if elem is None:
            elem = OxmlElement(tag)
            borders.append(elem)
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), size)
        elem.set(qn("w:space"), "0")
        elem.set(qn("w:color"), color)


def remove_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        elem = borders.find(qn(tag))
        if elem is None:
            elem = OxmlElement(tag)
            borders.append(elem)
        elem.set(qn("w:val"), "nil")


def length_to_twips(length):
    return int(length.cm / 2.54 * 1440)


def set_table_width(table, widths):
    table.autofit = False
    total = sum(length_to_twips(w) for w in widths)
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(total))
    for row in table.rows:
        for i, width in enumerate(widths):
            if i < len(row.cells):
                row.cells[i].width = width


def clear_document(doc: Document):
    body = doc._body._element
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def add_para(doc, text="", style="Normal", align=None, first_indent=True, size=9):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if style in {"Normal", "Body Text", "First Paragraph", "样式1"} and first_indent:
        p.paragraph_format.first_line_indent = Cm(0.66)
        p.paragraph_format.line_spacing = 1.0
    if text:
        run = p.add_run(text)
        set_run_font(run, size=size)
    return p


def add_mixed_para(doc, parts, style="Normal", align=None, first_indent=True, size=9):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if style in {"Normal", "Body Text", "First Paragraph", "样式1"} and first_indent:
        p.paragraph_format.first_line_indent = Cm(0.66)
    for text, bold, east_asia in parts:
        r = p.add_run(text)
        set_run_font(r, size=size, east_asia=east_asia or "宋体", bold=bold)
    return p


def add_heading(doc, text, level=1):
    style = f"Heading {level}"
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    set_run_font(r, size=10.5 if level == 1 else 9, east_asia="黑体", bold=True)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph(style="Body Text")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(text)
    set_run_font(r, size=7.5)
    return p


def add_placeholder(doc, text):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    set_table_width(table, [Cm(14.4)])
    set_table_borders(table, color="B8C0CC", size="6")
    table.rows[0].height = Cm(3.25)
    table.rows[0].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
    cell = table.cell(0, 0)
    cell.width = Cm(14.4)
    set_cell_shading(cell, "F3F6FA")
    set_cell_margins(cell, top=180, bottom=180, start=160, end=160)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=8, east_asia="宋体")
    add_para(doc, "", style="Normal", first_indent=False, size=6)


def add_equation(doc, expr, number):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(f"{expr}    ({number})")
    set_run_font(r, size=8.5)


def add_table(doc, caption, headers, rows, widths=None, note=None):
    cap = add_caption(doc, caption)
    cap.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    if widths:
        set_table_width(table, widths)
    set_table_borders(table)
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(hdr[i], "E8EDF4")
        set_cell_margins(hdr[i])
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        set_run_font(r, size=7.5, east_asia="黑体", bold=True)
        if widths:
            hdr[i].width = widths[i]
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[i])
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run("" if val is None else str(val))
            set_run_font(r, size=7.5)
            if widths:
                cells[i].width = widths[i]
    if note:
        p = add_para(doc, note, style="Body Text", first_indent=False, size=7.5)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return table


def fmt4(x):
    try:
        if pd.isna(x) or x == "":
            return ""
        return f"{float(x):.4f}"
    except Exception:
        return str(x)


def dataset_stats():
    df = pd.read_csv(ROOT / "data/final/dataset_2025_base.csv")
    labels = df["label_3c"].value_counts().to_dict()
    has_text = df["disclosure_fulltext"].fillna("").astype(str).str.len().gt(0)
    return {
        "rows": len(df),
        "stocks": df["stock_id"].nunique(),
        "date_min": df["trade_date"].min(),
        "date_max": df["trade_date"].max(),
        "down": int(labels.get("down", 0)),
        "neutral": int(labels.get("neutral", 0)),
        "up": int(labels.get("up", 0)),
        "has_text": int(has_text.sum()),
        "coverage": has_text.mean() * 100,
        "pdf_sum": int(pd.to_numeric(df["pdf_count"], errors="coerce").fillna(0).sum()),
    }


def load_result_tables():
    price = pd.read_csv(ROOT / "results/thesis_pipeline/price_extended_experiments_summary.csv")
    text = pd.read_csv(ROOT / "results/thesis_pipeline/text_experiments_summary.csv")
    llm = pd.read_csv(ROOT / "results/thesis_pipeline/llm_experiments_summary.csv")

    price_names = {
        "B1 LogReg",
        "B3 LSTM",
        "B4 GRU",
        "B6 Transformer",
        "B7 LSTM-Attn",
        "B8 Price Ensemble (B3+B4+B7)",
        "B14 Price Threshold Tune (on B8)",
    }
    price_rows = []
    for _, r in price[price["experiment"].isin(price_names)].iterrows():
        price_rows.append(
            [
                r["experiment"],
                fmt4(r["val_macro_f1"]),
                fmt4(r["test_accuracy"]),
                fmt4(r["test_macro_f1"]),
                fmt4(r["test_balanced_accuracy"]),
            ]
        )

    text_rows = []
    keep_text = [
        "A6 HeadTail (original)",
        "A6 Evidence Blocks",
        "A7 HeadTail TextOnly len192",
        "A8 TF-IDF Char(3,5) TextOnly",
        "C1 B8 + A8 TF-IDF",
    ]
    for _, r in text[text["experiment"].isin(keep_text)].iterrows():
        text_rows.append(
            [
                r["experiment"],
                fmt4(r["val_all_macro_f1"]),
                fmt4(r["val_text_only_macro_f1"]),
                fmt4(r["test_all_macro_f1"]),
                fmt4(r["test_text_only_macro_f1"]),
            ]
        )

    llm_keep = [
        "C1 B8 + Qwen-Plus (100+100)",
        "C2 B8 + Qwen-Plus Conditional (100+100)",
        "C3 B14 + Qwen-Turbo Refiner (unc<=0.45 AdvGrid)",
        "C4 B14 + Qwen-Turbo Refiner (unc<=0.45 + threshold)",
        "C4 B14 + Qwen-Flash Refiner (unc<=0.45 + threshold)",
        "C5 B14 + Qwen-Turbo Refiner Meta (negative)",
    ]
    note_map = {
        "C1 B8 + Qwen-Plus (100+100)": "全样本文本融合未超过价格主干",
        "C2 B8 + Qwen-Plus Conditional (100+100)": "条件融合接近B8但仍低于B14",
        "C3 B14 + Qwen-Turbo Refiner (unc<=0.45 AdvGrid)": "低置信公告精修，阈值前略升",
        "C4 B14 + Qwen-Turbo Refiner (unc<=0.45 + threshold)": "当前整体最优结果",
        "C4 B14 + Qwen-Flash Refiner (unc<=0.45 + threshold)": "同口径下弱于qwen-turbo",
        "C5 B14 + Qwen-Turbo Refiner Meta (negative)": "学习式selector为负结果",
    }
    llm_rows = [["B14 Price Threshold Tune (on B8)", "0.5385", "0.4712", "0.4749", "当前最强纯价格主干"]]
    for _, r in llm[llm["experiment"].isin(llm_keep)].iterrows():
        llm_rows.append(
            [
                r["experiment"],
                fmt4(r["test_all_days_accuracy"]),
                fmt4(r["test_all_days_macro_f1"]),
                fmt4(r["test_balanced_accuracy"]),
                note_map.get(r["experiment"], ""),
            ]
        )
    return price_rows, text_rows, llm_rows


REFERENCES = [
    "FISCHER T, KRAUSS C. Deep learning with long short-term memory networks for financial market predictions [J]. European Journal of Operational Research, 2018, 270(2): 654-669.",
    "NELSON D M Q, PEREIRA A C M, DE OLIVEIRA R A. Stock market's price movement prediction with LSTM neural networks [C]//2017 International Joint Conference on Neural Networks (IJCNN). IEEE, 2017: 1419-1426.",
    "KE G, MENG Q, FINLEY T, et al. LightGBM: A highly efficient gradient boosting decision tree [J]. Advances in Neural Information Processing Systems, 2017, 30.",
    "DEVLIN J, CHANG M W, LEE K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding [C]//Proceedings of NAACL-HLT. 2019: 4171-4186.",
    "VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need [J]. Advances in Neural Information Processing Systems, 2017, 30.",
    "DING X, ZHANG Y, LIU T, et al. Deep learning for event-driven stock prediction [C]//IJCAI. 2015: 2327-2333.",
    "HU Z, LIU W, BIAN J, et al. Listening to chaotic whispers: A deep learning framework for news-oriented stock trend prediction [C]//Proceedings of WSDM. 2018: 261-269.",
    "XU Y, COHEN S B. Stock movement prediction from tweets and historical prices [C]//Proceedings of ACL. 2018: 1970-1979.",
    "HOCHREITER S, SCHMIDHUBER J. Long short-term memory [J]. Neural Computation, 1997, 9(8): 1735-1780.",
    "CHO K, VAN MERRIËNBOER B, GULÇEHRE Ç, et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation [C]//Proceedings of EMNLP. 2014: 1724-1734.",
    "ZHANG X, ZHAO J, LECUN Y. Character-level convolutional networks for text classification [J]. Advances in Neural Information Processing Systems, 2015, 28.",
    "DOSHI-VELEZ F, KIM B. Towards a rigorous science of interpretable machine learning [J]. arXiv preprint arXiv:1702.08608, 2017.",
    "LUNDBERG S M, LEE S I. A unified approach to interpreting model predictions [J]. Advances in Neural Information Processing Systems, 2017, 30.",
    "MILLER T. Explanation in artificial intelligence: Insights from the social sciences [J]. Artificial Intelligence, 2019, 267: 1-38.",
    "LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks [J]. Advances in Neural Information Processing Systems, 2020, 33: 9459-9474.",
    "YAO S, ZHAO J, YU D, et al. ReAct: Synergizing reasoning and acting in language models [J]. arXiv preprint arXiv:2210.03629, 2022.",
    "SCHICK T, DWIVEDI-YU J, DESSÌ R, et al. Toolformer: Language models can teach themselves to use tools [J]. Advances in Neural Information Processing Systems, 2023, 36: 68539-68551.",
]


def build_paper():
    stats = dataset_stats()
    price_rows, text_rows, llm_rows = load_result_tables()
    shutil.copyfile(TEMPLATE, OUT_PAPER)
    doc = Document(str(OUT_PAPER))
    clear_document(doc)

    # Front matter
    p = doc.add_paragraph(style="Subtitle")
    r = p.add_run("基于价格感知公告精修的A股短期方向预测与可解释性方法")
    set_run_font(r, size=10.5, east_asia="宋体")
    p = doc.add_paragraph(style="作者")
    r = p.add_run("王雷鸣")
    set_run_font(r, size=9)
    r = p.add_run("1")
    set_run_font(r, size=9)
    add_para(doc, "1(西北工业大学 软件学院,陕西省西安市  710129)", style="单位", first_indent=False)
    add_para(doc, "A-share Short-term Direction Prediction and Explainability Method Based on Price-aware Announcement Refinement", style="Title", first_indent=False)
    add_para(doc, "WANG Lei-Ming1", style="Name", first_indent=False)
    add_para(doc, "1(School of Software, Northwestern Polytechnical University, Xi'an 710129, China)", style="Depart.Correspond", first_indent=False)
    add_para(doc, "+ Corresponding author: E-mail: liweiwei@nuaa.edu.cn", style="Depart.Correspond", first_indent=False)
    add_para(doc, "Received 2026-00-00; Accepted 2026-00-00", style="Date", first_indent=False)
    add_para(doc, "Wang LM. A-share short-term direction prediction and explainability method based on price-aware announcement refinement. Journal of Software, 2026, XX(X): 1-XX.", style="Information", first_indent=False)

    add_mixed_para(
        doc,
        [
            ("Abstract", True, None),
            (": Short-term direction prediction for A-share stocks is a noisy and weak-signal task, in which price sequences cover all trading days but cannot directly express disclosure events, while announcement text contains event information but suffers from sparse coverage and template noise. This paper proposes a price-aware announcement refinement method for short-term direction prediction and post-hoc explainability. Using 100 A-share stocks in 2025, a trade-day-level dataset is constructed from daily quotations, listed-company announcements, PDF full texts and disclosure-quality proxy variables. The method first builds a price backbone from technical indicators and disclosure proxies, trains LSTM, GRU and BiLSTM-Attention price experts, and obtains a three-expert ensemble with direction-threshold enhancement. For text information, HeadTail-BERT, Evidence Blocks and character-level TF-IDF baselines are implemented. Instead of calling a large language model on all samples, qwen-turbo is only triggered for low-confidence price-backbone samples with announcement text, and its structured keep/override judgment is fused through a validation-selected gate. Experiments show that price sequences remain the dominant signal under the current data coverage, while announcement text and LLM refinement provide limited but meaningful marginal gains on selected samples. The final method reaches 0.5385 accuracy, 0.4716 macro-F1 and 0.4754 balanced accuracy on the test set. In addition, this paper designs a memory-augmented adversarial explanation agent that organizes price evidence, textual evidence, refiner decisions, historical similar cases and counterfactual checks into a review-oriented report. The results indicate that selective price-aware refinement is a more reliable strategy than full-sample text or LLM replacement for the current A-share short-term prediction setting.", False, None),
        ],
        style="Normal",
        first_indent=False,
    )
    add_mixed_para(
        doc,
        [
            ("Key words", True, None),
            (": A-share short-term direction prediction; disclosure text; price-volume time series; multimodal fusion; large language model; explainability agent", False, None),
        ],
        style="Key words",
        first_indent=False,
    )
    add_mixed_para(
        doc,
        [
            ("摘  要", True, "黑体"),
            (": A股短期方向预测同时受到市场噪声、事件冲击和样本时变性的影响。单一价格序列能够覆盖全部交易日，但难以直接表达上市公司公告中的事件信息；单一文本模型虽可捕捉公告语义，却受公告覆盖率不足、文本模板化和事件强度差异限制。针对上述问题，本文提出一种基于价格感知公告精修的短期方向预测与可解释性方法。研究以100只A股股票为对象，构建覆盖2025年全年交易日的主训练数据集，将日频量价、公告PDF全文、公告覆盖代理变量和三分类方向标签统一到“股票—交易日”粒度。方法上，首先构造多窗口收益、波动率、均线偏离、RSI、MACD、ATR及公告覆盖代理特征，训练LSTM、GRU和BiLSTM-Attention三类深度价格专家，并通过三专家线性集成与方向阈值增强形成价格主干；其次实现HeadTail-BERT、Evidence Blocks和字符级TF-IDF等公告文本分支；最后仅在价格主干低置信且样本存在公告文本时调用qwen-turbo进行结构化keep/override精修，并通过验证集门控完成概率融合。实验结果表明，当前数据条件下价格序列仍是最稳定的主导信号，公告文本和大语言模型更适合作为局部补充而非全样本替代。最终方法在测试集上取得0.5385的accuracy、0.4716的macro-F1和0.4754的balanced accuracy，较纯价格主干获得小幅但稳定的边际提升。进一步地，本文设计记忆增强对抗式证据链Agent，将价格侧证据、公告侧证据、LLM精修判断、历史相似案例与反事实检查组织为面向人工复核的结构化解释报告。研究说明，在高噪声金融预测场景中，选择性精修与可复核解释比无约束地引入文本或大模型更具实际价值。", False, None),
        ],
        style="Normal",
        first_indent=False,
    )
    add_mixed_para(
        doc,
        [
            ("关键词", True, "黑体"),
            (":A股短期方向预测；公告文本；多模态融合；大语言模型；可解释性分析", False, None),
        ],
        style="关键词",
        first_indent=False,
    )
    add_para(doc, "中图法分类号:\tTP181　　　文献标识码: A", style="分类号", first_indent=False)

    # Main paper
    add_heading(doc, "引言", 1)
    add_para(doc, "股票短期方向预测旨在根据历史行情、成交行为和外部事件信息判断股票在未来较短窗口内的价格方向，是金融智能分析、量化研究和风险复核中的基础问题。与中长期价值评估相比，短期方向更容易受到资金行为、市场情绪、行业联动和突发事件共同影响，表现出高噪声、弱信号和强时变等特点[1,2]。在A股市场中，上市公司公告又构成重要的法定信息披露渠道，业绩预告、重大合同、并购重组、回购增持、监管问询及风险提示等事件，都可能在短期内改变投资者预期。因而，如何在稳定利用价格序列的同时吸收公告文本中的事件线索，是短期方向预测中具有现实意义的问题。")
    add_para(doc, "现有股票预测方法大体经历了从技术指标和传统机器学习，到深度时序建模，再到价格、文本和外部知识融合的发展过程。价格侧方法能够在全交易日口径下工作，并且具有较好的样本覆盖优势；LSTM、GRU、Transformer等深度模型可以进一步刻画非线性时序关系[5,9,10]。文本侧方法则试图利用新闻、公告、社交媒体等非结构化信息补充价格序列难以直接表达的事件冲击[6-8]。然而，真实A股公告数据并不满足“文本每天存在且信息密度稳定”的理想条件。大量交易日没有公告文本，已有公告中也存在模板化、程序性和弱交易性内容。若直接将文本模型或大语言模型作为全样本主分类器，容易在少数有用事件上获得局部收益，却在全样本口径下引入噪声。")
    add_para(doc, "金融预测系统还面临解释不足的问题。单个down、neutral或up标签很难直接支持研究复盘、人工核查和风险问责。若解释仅由语言模型自由生成，则可能出现证据不可追溯、把相关性误写为因果、对低置信样本过度确定等问题[12-14]。因此，本文将预测与解释区分为两个层次：核心预测链路仍以经严格时间切分验证的价格主干为基础，公告文本和大语言模型只在低置信且存在文本证据的样本上发挥补充作用；解释层则在预测完成后组织价格、文本、历史案例和反事实信息，为人工复核提供可追溯证据链。")
    add_para(doc, "基于上述认识，本文提出基于价格感知公告精修的A股短期方向预测与可解释性方法。本文的主要工作包括：第一，构建覆盖100只A股股票和2025年全年交易日的交易日级主训练表，并将公告PDF全文聚合到股票—交易日粒度；第二，建立由LSTM、GRU和BiLSTM-Attention组成的深度价格专家体系，通过三专家集成和方向阈值增强得到稳健价格主干；第三，实现公告文本分支和低置信公告精修机制，仅对价格主干不确定且存在公告文本的样本调用qwen-turbo进行结构化判断；第四，设计记忆增强对抗式证据链Agent，将预测结果转化为面向人工复核的解释报告。")
    add_placeholder(doc, "[此处插入图1：研究总体技术路线图，展示数据构建、价格主干、公告精修、融合预测与证据链解释之间的关系]")
    add_caption(doc, "图 1  研究总体技术路线图")

    add_heading(doc, "相关工作", 1)
    add_heading(doc, "价格序列与短期方向预测", 2)
    add_para(doc, "价格序列建模是股票方向预测中最常见的技术路线。早期研究通常基于收益率、波动率、成交量、均线和技术指标构造特征，再使用逻辑回归、支持向量机或梯度提升树等模型进行分类[3]。随着深度学习方法发展，研究者进一步将股票价格预测转化为序列表示学习问题，利用LSTM、GRU、CNN或Transformer捕捉多期价格中的非线性依赖[1,2,5,9,10]。这类方法的主要优势在于数据覆盖稳定，所有交易日均有价格和成交数据；不足在于价格本身是市场综合结果，难以显式区分公告事件、行业消息和流动性变化等外部原因。")
    add_heading(doc, "公告文本与事件驱动预测", 2)
    add_para(doc, "事件驱动股票预测关注非结构化文本对价格方向的边际信息。Ding等将事件抽取与深度学习结合，用于刻画事件对股票走势的影响[6]；Hu等利用新闻信息构建面向股票趋势预测的深度框架[7]；Xu和Cohen则将历史价格与社交媒体文本共同用于股价运动预测[8]。在中文A股场景中，公告文本具有法定披露、格式规范和事件类型丰富等特点，但也存在篇幅较长、模板化表达多、同一交易日多份公告混杂等问题。因而，公告文本建模不能简单等同于一般情感分类，而需要结合事件强度、文本来源和价格状态进行选择性利用。")
    add_heading(doc, "大语言模型辅助金融文本理解", 2)
    add_para(doc, "大语言模型在长文本理解、结构化抽取和推理说明方面具有优势，但在高噪声金融预测中直接作为主分类器仍存在明显风险。一方面，LLM可能对少量公告样本给出较丰富解释；另一方面，若对全样本无差别调用，模型容易受到提示词、文本长度和事件模板的影响，并可能产生不可复核的过度判断。本文采取更保守的使用方式：不让LLM替代价格主干，而是把qwen-turbo作为低置信公告样本上的局部精修器，要求其输出action、label、confidence、materiality和event_type等结构化字段，并在验证集门控规则约束下才参与融合。")
    add_heading(doc, "可解释性分析与证据链生成", 2)
    add_para(doc, "可解释性研究强调模型输出应能够被使用者理解、核查和质疑[12-14]。在金融预测中，解释不仅要说明模型为什么给出某个方向，还要标识证据是否充分、不同信息源是否冲突以及哪些条件变化可能导致预测翻转。检索增强生成、工具调用和推理—行动协同机制为构建证据链解释提供了技术基础[15-17]。本文的可解释性模块借鉴上述思想，但将其定位为事后解释与人工复核支持层，而非替代核心预测模型的端到端自动决策系统。")

    add_heading(doc, "价格感知公告精修方法", 1)
    add_heading(doc, "任务定义与数据构建", 2)
    add_para(doc, f"本文研究对象为选定的{stats['stocks']}只A股股票，样本粒度为“股票—交易日”。围绕该股票池，项目完成了2025年全年日行情抓取、上市公司公告目录抓取、公告PDF下载和PDF正文抽取，并形成主训练表dataset_2025_base。该表共{stats['rows']:,}条样本，日期范围为{stats['date_min']}至{stats['date_max']}；其中有公告文本的样本为{stats['has_text']:,}条，覆盖率为{stats['coverage']:.2f}%，累计处理公告PDF {stats['pdf_sum']:,}份。主表字段包括open、high、low、close、volume、amount等价格字段，close_t1和ret_t1等标签构造字段，以及disclosure_fulltext、pdf_count、need_ocr_count等公告字段。")
    add_equation(doc, r"ret_{i,t+1}=(close_{i,t+1}-close_{i,t})/close_{i,t}", 1)
    add_para(doc, "本文将短期方向预测定义为三分类任务。若下一交易日收益率高于+1%，则样本标记为up；若低于-1%，则标记为down；其余样本标记为neutral。该设置能够过滤微小价格扰动，并显式保留“无明显方向”的中间状态。标签生成过程只使用close_t1和ret_t1作为监督信号，二者不参与任何模型输入。")
    add_equation(doc, "y_{i,t}=up, 若 ret_{i,t+1}>0.01；down, 若 ret_{i,t+1}<-0.01；neutral, 其他情况", 2)
    add_para(doc, "为控制时间泄漏，本文遵循严格的时序切分原则。价格模型使用全局日期比例切分，训练集、验证集和测试集比例分别为0.7、0.1和0.2；文本模型和LLM相关实验多数采用固定日期边界，其中2025-09-10及以前为训练集，2025-09-11至2025-10-22为验证集，2025-10-23以后为测试集。评价指标包括accuracy、macro-F1和balanced accuracy，其中macro-F1与balanced accuracy更能反映down和up等方向类样本的识别效果。")
    add_placeholder(doc, "[此处插入图2：主训练数据集构成与标签分布概览，包含股票数、样本数、公告覆盖率、PDF数量和down/neutral/up占比]")
    add_caption(doc, "图 2  主训练数据集构成与标签分布概览")
    add_table(
        doc,
        "表 1  主训练数据集统计表",
        ["统计项", "数值", "说明"],
        [
            ["股票数量", stats["stocks"], "选定A股股票池"],
            ["样本粒度", "股票—交易日", "一行对应一只股票在一个交易日的状态"],
            ["样本总数", f"{stats['rows']:,}", "主训练表dataset_2025_base"],
            ["日期范围", f"{stats['date_min']} 至 {stats['date_max']}", "覆盖2025年全年交易日"],
            ["公告文本样本", f"{stats['has_text']:,}", f"文本覆盖率{stats['coverage']:.2f}%"],
            ["公告PDF数量", f"{stats['pdf_sum']:,}", "已下载并处理的公告PDF"],
            ["down / neutral / up", f"{stats['down']:,} / {stats['neutral']:,} / {stats['up']:,}", "三分类标签分布"],
        ],
        widths=[Cm(3.0), Cm(3.8), Cm(7.8)],
    )

    add_heading(doc, "价格特征工程与深度价格专家", 2)
    add_para(doc, "价格分支是本文的核心主干。系统按stock_id分组并按trade_date排序，构造多窗口收益率、开高低收价差、跳空幅度、成交量与成交额变化、均线偏离、收益波动率以及RSI、MACD、布林带宽度和ATR等技术指标。与此同时，本文将pdf_count、ocr_ratio、has_text、text_len和keyword_hits等公告覆盖代理变量纳入价格特征，使价格模型在不直接读取公告语义的情况下，也能感知信息披露强度和文本质量差异。")
    add_para(doc, "深度价格模型进一步构造最近20个交易日的序列输入。每个样本包含历史序列特征seq_x、有效时间步标记seq_mask、当前日静态特征static_x和股票embedding索引stock_idx。历史不足20日的样本使用零填充并由seq_mask标记有效长度；数值标准化只在训练集上估计均值和标准差，再应用于验证集与测试集。本文实现的价格专家包括LSTM、GRU、TCN、Transformer、BiLSTM-Attention和BiGRU-Attention等结构，训练时统一使用AdamW优化器、类别加权交叉熵、梯度裁剪和早停策略。")
    add_placeholder(doc, "[此处插入图3：价格特征工程与深度价格专家建模流程，展示原始行情、技术指标、20日序列、静态特征、股票embedding和专家输出]")
    add_caption(doc, "图 3  价格特征工程与深度价格专家建模流程")

    add_heading(doc, "三专家价格集成与方向阈值增强", 2)
    add_para(doc, "单模型实验表明，LSTM价格专家、GRU价格专家和BiLSTM-Attention价格专家是当前最稳定的三个价格专家。为降低单模型结构偏差，本文在验证集上对三者的线性权重进行simplex搜索，并以macro-F1、balanced accuracy和accuracy为排序优先级。当前正式权重为LSTM=0.15、GRU=0.15、BiLSTM-Attention=0.70。")
    add_equation(doc, r"p_{B8}=0.15p_{LSTM}+0.15p_{GRU}+0.70p_{BiLSTM-Attn}", 3)
    add_para(doc, "在三专家集成基础上，本文进一步引入方向阈值增强，形成B14价格主干。该机制并不重训模型，也不改写所有样本，而是仅检查原本由argmax判为neutral的边界样本：当p_down达到0.41且不小于p_up时，将预测从neutral改写为down；当p_up达到0.38且大于p_down时，将预测从neutral改写为up；其他情况保持原预测。该规则的作用是提高方向类样本的边界识别能力，同时控制对整体稳定性的扰动。")
    add_equation(doc, "ŷ=down, 若argmax(p)=neutral且p_down≥0.41且p_down≥p_up；ŷ=up, 若argmax(p)=neutral且p_up≥0.38且p_up>p_down；否则ŷ=argmax(p)", 4)
    add_placeholder(doc, "[此处插入图4：三专家价格集成与方向阈值增强流程，突出三专家权重、neutral边界样本检查和down/up阈值改写]")
    add_caption(doc, "图 4  三专家价格集成与方向阈值增强流程")

    add_heading(doc, "公告文本表示与低置信门控", 2)
    add_para(doc, "公告文本分支主要用于评估公告语义是否具有可利用的边际信息。考虑到A股公告篇幅长、模板化表达多、关键信息分布稀疏，本文实现三条文本路线：HeadTail-BERT保留公告开头和结尾信息并使用预训练语言模型进行分类[4]；Evidence Blocks根据金融关键词、标题匹配和片段位置筛选高密度证据块；字符级TF-IDF文本基线则利用中文字符n-gram表示，在CPU约束和小样本文本条件下提供稳健对照[11]。")
    add_para(doc, "文本分支训练主要使用has_text=1的样本。为实现与价格分支在全样本空间上的对齐，对于无公告文本样本，系统在all-day输出阶段回填均匀概率，而不是制造虚假的文本置信度。实验设计上，本文不把文本模型作为全样本主模型，而是检验其在文本存在样本中的局部有效性，以及与价格主干融合时是否能够提供稳定增益。")
    add_para(doc, "大语言模型精修机制进一步采用低置信门控。设价格主干的最大类别概率为base_conf，只有当样本存在公告文本且base_conf不超过0.45时，才调用qwen-turbo读取价格主干概率、预测标签和公告HeadTail文本。LLM输出结构化字段，包括action、label、prob_down、prob_neutral、prob_up、confidence、materiality、event_type和routine_flag。")
    add_equation(doc, r"Gate_{LLM}=I(has\_text=1)\cdot I(base\_conf\le0.45)", 5)

    add_heading(doc, "价格感知公告精修与最终融合", 2)
    add_para(doc, "LLM输出不会被无条件采纳。系统在验证集上搜索融合规则，要求样本同时满足action=override、confidence≥0.75、materiality≥0.55和base_conf≤0.45，才允许LLM概率参与最终融合。当前最优融合采用blend方式，即通过75%的价格主干概率和25%的LLM概率进行线性组合；若门控未命中，则保持价格主干输出不变。最后，系统对融合后的概率再执行一次方向阈值调优，得到最终C4预测链路。")
    add_equation(doc, "p_final=0.75 p_backbone + 0.25 p_LLM, 若 Gate=1；p_final=p_backbone, 若 Gate=0", 6)
    add_para(doc, "这一设计的核心不是扩大LLM调用范围，而是控制其作用边界。对于高置信价格样本或无公告样本，最终预测完全由价格主干决定；对于低置信且有公告文本的少量样本，LLM只承担谨慎精修角色，并且必须通过结构化置信度和事件重要性门控。")
    add_placeholder(doc, "[此处插入图5：价格感知公告精修与最终融合流程，展示B14价格主干、低置信公告候选、qwen-turbo结构化输出、门控blend和最终阈值]")
    add_caption(doc, "图 5  价格感知公告精修与最终融合流程")

    add_heading(doc, "实验与评估", 1)
    add_heading(doc, "实验设置", 2)
    add_para(doc, "本文实验围绕三类问题展开：第一，价格分支中不同深度时序专家和集成模型的表现；第二，公告文本分支及其与价格主干的融合效果；第三，qwen-turbo低置信公告精修是否能在严格无泄漏口径下带来边际收益。所有正式结果均基于时间切分和字段隔离，close_t1与ret_t1仅用于标签构造，不进入模型特征。旧dynamic gate实验中曾出现未来收益字段混入的问题，本文不将其作为正式结论。")
    add_para(doc, "评价指标包括accuracy、macro-F1和balanced accuracy。由于neutral类占比超过一半，单纯accuracy容易高估模型对多数类的偏好，因此本文更关注macro-F1和balanced accuracy。对于文本模型，还区分all-day口径和text-present-only口径：前者考察全交易日部署效果，后者仅考察有公告文本样本上的文本识别能力。")

    add_heading(doc, "价格分支实验结果", 2)
    add_table(
        doc,
        "表 2  价格分支主要模型测试结果",
        ["模型", "Val Macro-F1", "Test Acc.", "Test Macro-F1", "Test BAcc"],
        price_rows,
        widths=[Cm(4.8), Cm(2.3), Cm(2.3), Cm(2.5), Cm(2.5)],
    )
    add_para(doc, "表2显示，深度时序模型整体优于基础价格逻辑回归。B3 LSTM、B4 GRU和B7 LSTM-Attention在不同指标上表现稳定，三专家集成B8进一步提升了综合表现。B14在B8基础上仅进行方向阈值增强，测试集macro-F1由0.4706提升至0.4712，balanced accuracy由0.4743提升至0.4749，说明对neutral边界样本的轻量修正比继续增加模型复杂度更具收益。")
    add_placeholder(doc, "[此处插入图6：价格分支主要模型性能对比，可采用分组柱状图展示accuracy、macro-F1和balanced accuracy]")
    add_caption(doc, "图 6  价格分支主要模型性能对比")

    add_heading(doc, "文本模型与融合模型结果", 2)
    add_table(
        doc,
        "表 3  公告文本与价格融合分支实验结果",
        ["实验", "Val All Macro-F1", "Val Text Macro-F1", "Test All Macro-F1", "Test Text Macro-F1"],
        text_rows,
        widths=[Cm(4.8), Cm(2.4), Cm(2.5), Cm(2.5), Cm(2.5)],
    )
    add_para(doc, "表3表明，文本信息在有公告样本上确实包含可利用信号。A8字符级TF-IDF在text-present-only口径下测试集macro-F1达到0.3911，高于当前CPU约束下的HeadTail-BERT和Evidence Blocks分支。然而，放到all-day全样本口径后，独立文本模型的macro-F1明显低于价格主干，原因在于公告文本覆盖率仅19.08%，且大量公告并不直接对应短期方向信号。C1后融合实验几乎追平B8价格集成，但没有稳定超过B14价格主干。")
    add_placeholder(doc, "[此处插入图7：文本与融合分支主要实验结果对比，区分all-day与text-present-only口径]")
    add_caption(doc, "图 7  文本与融合分支主要实验结果对比")

    add_heading(doc, "低置信公告精修的边际贡献", 2)
    add_table(
        doc,
        "表 4  LLM低置信公告精修与融合实验结果",
        ["实验", "Test Acc.", "Test Macro-F1", "Test BAcc", "说明"],
        llm_rows,
        widths=[Cm(5.2), Cm(2.2), Cm(2.5), Cm(2.3), Cm(3.0)],
    )
    add_para(doc, "表4显示，直接使用LLM文本分类或较宽松的文本融合并不能稳定超过价格主干。当前整体最优结果来自C4，即B14价格主干、qwen-turbo低置信公告精修、验证集门控blend和最终方向阈值调优的组合，其测试集accuracy为0.5385、macro-F1为0.4716、balanced accuracy为0.4754。与纯价格B14相比，提升幅度很小，但在严格无泄漏、固定门控约束下可复现，因而具有方法论意义。")
    add_para(doc, "从调用行为看，qwen-turbo在验证集180个候选样本中仅给出12个override，在测试集328个候选样本中仅给出24个override，整体行为较为保守。这说明LLM的价值不在于替代价格主干，而在于对价格模型不确定且公告文本存在的少量样本进行有限修正。进一步的文本共识和学习式selector实验没有超过当前规则式精修路径，也支持了本文采用低自由度门控的设计选择。")
    add_placeholder(doc, "[此处插入图8：qwen-turbo低置信公告精修带来的边际增益，展示B8、B14、C3、C4的指标差异和override数量]")
    add_caption(doc, "图 8  qwen-turbo低置信公告精修带来的边际增益")

    add_heading(doc, "结果分析与方法边界", 2)
    add_para(doc, "综合实验可以得到三点结论。第一，价格序列仍是当前A股短期方向预测任务中的主导信号。无论基础逻辑回归、深度时序专家还是集成模型，价格分支在全样本口径下都保持最强稳定性。第二，公告文本并非没有价值，但其作用集中在有公告且公告具有交易实质性的局部样本；在文本覆盖不足和公告噪声较强时，直接扩大文本权重并不稳健。第三，LLM更适合被定位为低置信样本上的局部精修器和解释辅助器，而不是全样本方向分类器。")
    add_para(doc, "本文方法的指标提升并不夸张，但其价值在于明确了一个可复核的使用边界：先建立无泄漏价格主干，再用门控方式限制文本和LLM只在高边际价值样本上发挥作用。对于金融预测任务而言，严格字段审计、时间切分和保守融合比追求不可复现的高分更重要。")

    add_heading(doc, "可解释性框架与证据链Agent设计", 1)
    add_heading(doc, "可解释性任务定位", 2)
    add_para(doc, "本文可解释性模块不改变主预测模型，也不在预测阶段使用未来真实标签。其定位是预测结果的事后解释与人工复核支持：在模型给出down、neutral或up概率后，系统读取价格专家概率、阈值改写记录、公告证据、LLM精修日志和历史相似案例，生成结构化证据链与中文解释报告。该模块的目标不是证明模型一定正确，而是说明当前预测由哪些信息支持、哪些信息相互冲突、哪些条件变化可能导致结论翻转。")
    add_heading(doc, "记忆增强解释与相似案例检索", 2)
    add_para(doc, "为避免单样本解释过于孤立，本文设计历史记忆库。每个记忆单元对应一个历史“股票—交易日”样本，记录stock_id、trade_date、行业分组、价格信号、公告事件类型、模型概率、LLM action、最终预测、真实标签和解释摘要。对当前样本，系统从价格形态、公告事件、行业分组和概率结构四个维度计算相似度，并结合历史预测正确性、解释可靠性和时间衰减进行重排。")
    add_equation(doc, r"Score(i,j)=\alpha Sim(i,j)+\beta Reward(j)+\gamma Reliability(j)-\lambda Age(j)", 7)
    add_para(doc, "记忆库在正式预测和论文实验中必须遵守无未来信息原则。对于验证集或测试集样本，解释阶段只能检索训练集样本或预测时点之前的历史样本；若在案例复盘中展示真实标签，应明确其属于事后分析，而非预测时点可用信息。")
    add_heading(doc, "对抗式解释与反事实检查", 2)
    add_para(doc, "本文进一步设计对抗式多Agent解释机制，包括Explainer Agent、Adversarial Agent、Counterfactual Agent和Judge Agent。Explainer Agent负责从价格概率、公告证据和相似案例中生成支持性解释；Adversarial Agent专门寻找反证和冲突点，如专家分歧、低实质性公告、LLM过度override倾向或相似案例反向结果；Counterfactual Agent生成反事实条件，例如p_up低于方向阈值、materiality不足或公告被判定为routine时预测可能如何变化；Judge Agent最终综合支持、反证和反事实信息，输出审慎解释。")
    add_placeholder(doc, "[此处插入图9：记忆增强对抗式解释框架，展示历史记忆库、相似案例检索、四类Agent及Judge汇总]")
    add_caption(doc, "图 9  记忆增强对抗式解释框架")
    add_heading(doc, "面向人工复核的报告生成", 2)
    add_para(doc, "证据链Agent最终输出包括结构化字段和自然语言报告两部分。结构化字段便于存储、检索和后续评估，主要包括样本基本信息、最终预测、三类概率、价格侧证据、公告侧证据、LLM精修依据、历史相似案例、反证信息、反事实条件和复核建议。自然语言报告按照“预测结论—概率与置信度—价格证据—公告证据—历史案例—LLM精修—反证与风险—反事实条件—复核建议”的顺序展开。")
    add_para(doc, "报告语言需要保持克制，避免把相关性写成确定因果。对于文本不足、价格与公告冲突、低置信或外部信息不充分的样本，报告应明确提示人工进一步查看公告原文、同行业走势或相关资讯。通过这种方式，解释模块将模型输出转化为可追溯、可审计、可反驳的复核材料。")
    add_placeholder(doc, "[此处插入图10：面向人工复核的证据链解释报告生成流程，展示输入字段、证据组织、冲突检查和最终报告结构]")
    add_caption(doc, "图 10  面向人工复核的证据链解释报告生成流程")
    add_table(
        doc,
        "表 5  证据链Agent核心模块与输出说明",
        ["模块", "输入信息", "输出内容", "定位"],
        [
            ["价格信号解释", "价格专家概率、技术指标、阈值触发记录", "支持因素、反向因素、边界样本标识", "解释价格主干依据"],
            ["公告证据抽取", "公告标题、HeadTail文本、Evidence Blocks", "事件类型、证据片段、重要性判断", "提供可追溯文本证据"],
            ["LLM精修审计", "qwen-turbo结构化输出与门控条件", "keep/override依据、gate是否通过", "说明LLM是否影响最终预测"],
            ["历史记忆检索", "历史样本库、行业与概率结构", "相似案例与效用重排结果", "提供可比较复盘参照"],
            ["对抗与反事实", "支持证据、冲突证据、门控阈值", "反证点与可能翻转条件", "抑制过度解释"],
            ["报告生成", "全部结构化证据", "中文复核报告与风险提示", "面向人工审阅"],
        ],
        widths=[Cm(2.8), Cm(4.4), Cm(4.2), Cm(3.2)],
    )

    add_heading(doc, "总结", 1)
    add_para(doc, "本文围绕A股短期方向预测中的价格信号、公告文本和结果可解释性问题，提出了基于价格感知公告精修的预测与解释方法。研究构建了覆盖100只A股股票和2025年全年交易日的主训练数据集，在严格时间切分和字段隔离条件下，建立由LSTM、GRU和BiLSTM-Attention组成的深度价格专家体系，并通过三专家集成与方向阈值增强形成稳健价格主干。")
    add_para(doc, "实验结果表明，在当前样本规模和公告覆盖率条件下，价格序列仍是最稳定的信息来源；公告文本在有文本样本上具有一定预测价值，但难以在全交易日口径下稳定超过价格主干。qwen-turbo低置信公告精修在严格门控下带来了有限但可复现的边际增益，最终方法在测试集上取得0.5385的accuracy、0.4716的macro-F1和0.4754的balanced accuracy。该结果说明，大语言模型更适合被用作低置信样本的局部修正器和解释辅助器，而不是全样本主分类器。")
    add_para(doc, "本文还设计了记忆增强对抗式证据链Agent，将价格侧证据、公告侧证据、LLM精修判断、历史相似案例和反事实检查统一组织为面向人工复核的解释报告。该模块的意义在于把单一预测标签转化为可追溯、可审计和可反驳的证据结构，为研究复盘和人机协同分析提供支持。")
    add_para(doc, "本文仍存在一定局限。首先，实验只覆盖100只股票和2025年单一年份，模型在更长周期、更大股票池和不同市场环境中的稳定性仍需验证。其次，公告文本覆盖率较低，且不同公告的信息密度差异较大，限制了文本模态的全样本贡献。再次，可解释性Agent目前以框架设计和局部实现为主，历史记忆检索、对抗式解释和解释质量评价仍需进一步实验化。后续工作可从扩大数据范围、细化公告事件建模、优化门控融合策略、引入更多金融基础模型以及构建交互式复盘系统等方向继续推进。")

    add_para(doc, "致谢  *致谢内容.*", style="致谢", first_indent=False)
    add_para(doc, "References:", style="Reference", first_indent=False)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph(style="EndNote Bibliography")
        r = p.add_run(f"[{i}]\t{ref}")
        set_run_font(r, size=7)

    doc.save(str(OUT_PAPER))


FIGURES = [
    {
        "no": "图1",
        "name": "研究总体技术路线图",
        "pos": "引言末尾，贡献陈述之后",
        "func": "用一张总图概括数据、模型、融合和解释四层结构。",
        "elements": "股票池、行情数据、公告PDF、主训练表、价格专家、B14阈值增强、低置信公告精修、C4最终预测、证据链Agent。",
        "structure": "从左到右的流程图，上方为数据构建，中部为预测链路，下方为解释链路。",
    },
    {
        "no": "图2",
        "name": "主训练数据集构成与标签分布概览",
        "pos": "任务定义与数据构建小节，数据统计表之前",
        "func": "展示样本规模、公告覆盖率和三分类不平衡问题。",
        "elements": "100只股票、24185条样本、2025-01-02至2025-12-30、4615条有公告文本、19.08%覆盖率、down/neutral/up数量。",
        "structure": "左侧统计卡片，右侧标签分布柱状图或环形图，下方小条展示公告覆盖率。",
    },
    {
        "no": "图3",
        "name": "价格特征工程与深度价格专家建模流程",
        "pos": "价格特征工程与深度价格专家小节之后",
        "func": "说明价格主干输入和多专家建模过程。",
        "elements": "OHLCV、收益率、波动率、均线偏离、RSI、MACD、ATR、公告代理变量、20日序列、static_x、stock embedding、LSTM/GRU/BiLSTM-Attn。",
        "structure": "多输入汇聚到特征工程模块，再分流到三个价格专家并输出三分类概率。",
    },
    {
        "no": "图4",
        "name": "三专家价格集成与方向阈值增强流程",
        "pos": "三专家价格集成与方向阈值增强小节之后",
        "func": "解释B8到B14的转换机制。",
        "elements": "LSTM权重0.15、GRU权重0.15、BiLSTM-Attn权重0.70、p_down/p_neutral/p_up、neutral边界样本、down_thr=0.41、up_thr=0.38。",
        "structure": "左侧三专家加权，右侧neutral边界判定树，最后输出B14标签。",
    },
    {
        "no": "图5",
        "name": "价格感知公告精修与最终融合流程",
        "pos": "价格感知公告精修与最终融合小节之后",
        "func": "说明LLM不是全样本主分类器，而是低置信公告样本精修器。",
        "elements": "B14价格主干、has_text、base_conf≤0.45、qwen-turbo、action/confidence/materiality/event_type、gate、0.75/0.25 blend、最终阈值。",
        "structure": "主路径为价格主干，旁路为低置信公告精修，门控后回到最终输出。",
    },
    {
        "no": "图6",
        "name": "价格分支主要模型性能对比",
        "pos": "价格分支实验结果表之后",
        "func": "直观比较B1、B3、B4、B6、B7、B8、B14的测试指标。",
        "elements": "accuracy、macro-F1、balanced accuracy三组指标，突出B14。",
        "structure": "分组柱状图或点线图，横轴为模型，纵轴为指标，B14用橙色强调。",
    },
    {
        "no": "图7",
        "name": "文本与融合分支主要实验结果对比",
        "pos": "文本模型与融合模型结果表之后",
        "func": "展示文本模型在text-present-only和all-day口径下的差异。",
        "elements": "A6 HeadTail、A6 Evidence、A7 HeadTail TextOnly、A8 TF-IDF、C1 B8+A8，包含test all macro-F1和test text-only macro-F1。",
        "structure": "双口径柱状图，使用不同纹理或颜色区分全样本与有文本样本。",
    },
    {
        "no": "图8",
        "name": "qwen-turbo低置信公告精修带来的边际增益",
        "pos": "低置信公告精修的边际贡献小节之后",
        "func": "说明LLM贡献有限但可复现，强调保守override。",
        "elements": "B14、C3、C4指标对比，验证集180候选/12 override，测试集328候选/24 override。",
        "structure": "左侧指标小幅提升柱状图，右侧候选样本漏斗图。",
    },
    {
        "no": "图9",
        "name": "记忆增强对抗式解释框架",
        "pos": "对抗式解释与反事实检查小节之后",
        "func": "展示MAE-Agent的内部角色分工。",
        "elements": "历史记忆库、相似案例检索、Explainer Agent、Adversarial Agent、Counterfactual Agent、Judge Agent、最终解释。",
        "structure": "中心Judge汇总，左侧记忆库，右侧三个Agent并行输入。",
    },
    {
        "no": "图10",
        "name": "面向人工复核的证据链解释报告生成流程",
        "pos": "面向人工复核的报告生成小节之后",
        "func": "说明最终解释报告如何组织给人工审阅。",
        "elements": "预测结论、概率置信度、价格证据、公告证据、历史案例、LLM精修、反证与风险、反事实条件、复核建议。",
        "structure": "纵向流程或泳道图，从模型输出到结构化字段再到中文报告。",
    },
]


def figure_prompt(fig):
    zh = (
        f"请绘制一幅适合中文科技论文插图的“{fig['name']}”。画面采用白底或极浅灰底，蓝灰色为主色，少量橙色用于强调LLM、Agent或关键触发节点。"
        f"图形功能：{fig['func']}。必须包含元素：{fig['elements']}。推荐结构：{fig['structure']}。"
        "要求线条清晰、模块规整、中文标签简洁、无卡通风格、无拟物装饰、不要过多渐变，适合插入Word论文正文；所有文字保持可读，整体宽高比约16:9。"
    )
    en = (
        f"Create an academic paper figure titled '{fig['name']}' with a white or very light gray background, blue-gray primary colors, and subtle orange highlights for LLM/Agent/key trigger nodes. "
        f"Purpose: {fig['func']} Required elements: {fig['elements']} Suggested layout: {fig['structure']} Use clean lines, regular modules, readable labels, no cartoon or decorative style, 16:9 aspect ratio."
    )
    return zh, en


def build_fig_prompt_doc():
    shutil.copyfile(TEMPLATE, OUT_FIGS)
    doc = Document(str(OUT_FIGS))
    clear_document(doc)
    add_para(doc, "王雷鸣-小论文图表说明与生成提示词", style="Subtitle", first_indent=False)
    add_para(doc, "本文档用于说明正式论文中建议配置的图与表，并给出可直接用于GPT或图像生成模型的提示词。整体风格建议保持学术论文风格，白底或浅灰底，蓝灰色主色调，少量橙色突出LLM、Agent和关键门控节点。", style="Normal")

    for fig in FIGURES:
        add_heading(doc, f"{fig['no']}  {fig['name']}", 1)
        add_para(doc, f"建议插入位置：{fig['pos']}", style="Body Text")
        add_para(doc, f"论文功能：{fig['func']}", style="Body Text")
        add_para(doc, f"必须包含的元素：{fig['elements']}", style="Body Text")
        add_para(doc, f"推荐图形结构：{fig['structure']}", style="Body Text")
        add_para(doc, "视觉风格：学术论文风格；白底或浅灰底；蓝灰色主色调；少量橙色强调LLM、Agent或关键触发节点；线条清晰；模块规整；适合插入中文科技论文；不要卡通，不要拟物，不要过度复杂。", style="Body Text")
        zh, en = figure_prompt(fig)
        add_para(doc, "中文完整prompt：", style="Body Text", first_indent=False)
        add_para(doc, zh, style="Body Text")
        add_para(doc, "English prompt：", style="Body Text", first_indent=False)
        add_para(doc, en, style="Body Text")

    add_heading(doc, "表格设计说明", 1)
    table_specs = [
        ["表1", "主训练数据集统计表", "正式论文“任务定义与数据构建”小节", "字段包括统计项、数值、说明；可直接使用当前真实数据。"],
        ["表2", "价格分支主要模型测试结果", "正式论文“价格分支实验结果”小节", "字段包括模型、Val Macro-F1、Test Acc.、Test Macro-F1、Test BAcc；数据来自price_extended_experiments_summary。"],
        ["表3", "公告文本与价格融合分支实验结果", "正式论文“文本模型与融合模型结果”小节", "字段包括实验、Val All Macro-F1、Val Text Macro-F1、Test All Macro-F1、Test Text Macro-F1；数据来自text_experiments_summary。"],
        ["表4", "LLM低置信公告精修与融合实验结果", "正式论文“低置信公告精修的边际贡献”小节", "字段包括实验、Test Acc.、Test Macro-F1、Test BAcc、说明；数据来自llm_experiments_summary。"],
        ["表5", "证据链Agent核心模块与输出说明", "正式论文“面向人工复核的报告生成”小节", "字段包括模块、输入信息、输出内容、定位；属于方法设计表，不包含实验数值。"],
    ]
    add_table(doc, "表A  论文表格配置建议", ["表号", "表名", "建议位置", "字段与内容"], table_specs, widths=[Cm(1.5), Cm(3.7), Cm(4.5), Cm(4.8)])
    doc.save(str(OUT_FIGS))


def write_note():
    text = """本次重构说明

1. 版式参照方式
- 以《鲁文斌-小论文v2.0.docx》为Word模板，复用了其页面大小、页边距、标题层级、正文样式、图表题样式和参考文献样式。
- 正文使用参考论文中常见的“引言—相关工作—方法—实验—解释/分析—总结”论文节奏，图题和表题采用居中小字号形式。

2. 结构性调整
- 将原稿中偏项目说明的段落重组为正式论文表达。
- 新增“相关工作”部分，使价格预测、公告文本、LLM辅助和可解释性研究能够服务于本文方法提出。
- 将方法部分改写为“任务定义与数据构建—价格专家—方向阈值—低置信公告精修—融合机制”的闭环。
- 将可解释性Agent改写为后置解释与人工复核支持框架，避免夸大为已完成的核心预测实验。

3. 图表占位
- 正式论文中保留图1至图10的规范占位与图题。
- 数据表、价格结果表、文本结果表、LLM精修结果表和Agent模块表已直接生成。
- 独立附件《王雷鸣-小论文图表说明与生成提示词.docx》给出每幅图的功能、元素、结构和可复制prompt。

4. 后续建议人工确认
- 通讯作者与邮箱是否最终沿用初稿信息。
- 参考文献是否需要按学校或期刊要求进一步补齐DOI、页码或中文译名。
- 图像生成后，需将正式图片替换正文中的图位占位说明。
- 若后续补充更长时间跨度或更大股票池实验，应同步更新摘要、实验表和结论中的数据表述。
"""
    OUT_NOTE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    build_paper()
    build_fig_prompt_doc()
    write_note()
    print(json.dumps({"paper": str(OUT_PAPER), "figures": str(OUT_FIGS), "note": str(OUT_NOTE)}, ensure_ascii=False, indent=2))
