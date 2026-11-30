from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from docx import Document
from docx.oxml.ns import qn


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}


def twips_to_cm(v):
    if v is None:
        return None
    return round(int(v) / 1440 * 2.54, 3)


def pt(v):
    return None if v is None else round(v.pt, 2)


def fmt_len(v):
    return None if v is None else round(v.cm, 3)


def style_font(style):
    font = style.font
    return {
        "name": font.name,
        "size_pt": pt(font.size),
        "bold": font.bold,
        "italic": font.italic,
        "underline": font.underline,
    }


def para_fmt(p):
    f = p.paragraph_format
    return {
        "style": p.style.name if p.style is not None else None,
        "alignment": str(p.alignment),
        "left_indent_cm": fmt_len(f.left_indent),
        "first_line_indent_cm": fmt_len(f.first_line_indent),
        "space_before_pt": pt(f.space_before),
        "space_after_pt": pt(f.space_after),
        "line_spacing": f.line_spacing if isinstance(f.line_spacing, (int, float)) else str(f.line_spacing),
        "line_spacing_rule": str(f.line_spacing_rule),
    }


def run_font_summary(p):
    items = []
    for r in p.runs:
        if not r.text:
            continue
        rpr = r._element.rPr
        fonts = {}
        if rpr is not None and rpr.rFonts is not None:
            for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                val = rpr.rFonts.get(qn(f"w:{attr}"))
                if val:
                    fonts[attr] = val
        items.append(
            {
                "text": r.text[:40],
                "font_name": r.font.name,
                "fonts": fonts,
                "size_pt": pt(r.font.size),
                "bold": r.bold,
                "italic": r.italic,
            }
        )
    return items[:8]


def extract_doc(path: Path, out_dir: Path):
    doc = Document(str(path))
    out_dir.mkdir(parents=True, exist_ok=True)

    paragraphs = []
    style_counts = Counter()
    heading_like = []
    nonempty = 0
    for i, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        style = p.style.name if p.style is not None else ""
        style_counts[style] += 1
        if text:
            nonempty += 1
            if style.lower().startswith("heading") or style in {"Title", "Subtitle"} or text in {"摘要", "关键词", "参考文献"} or text[:2].isdigit():
                heading_like.append({"idx": i, "style": style, "text": text[:120]})
        paragraphs.append({"idx": i, "style": style, "text": p.text, "format": para_fmt(p), "runs": run_font_summary(p)})

    tables = []
    for ti, table in enumerate(doc.tables):
        rows = []
        for row in table.rows:
            rows.append([cell.text.replace("\n", " / ").strip() for cell in row.cells])
        tables.append({"idx": ti, "style": table.style.name if table.style is not None else None, "rows": rows})

    sections = []
    for sec in doc.sections:
        sections.append(
            {
                "page_width_cm": fmt_len(sec.page_width),
                "page_height_cm": fmt_len(sec.page_height),
                "top_margin_cm": fmt_len(sec.top_margin),
                "bottom_margin_cm": fmt_len(sec.bottom_margin),
                "left_margin_cm": fmt_len(sec.left_margin),
                "right_margin_cm": fmt_len(sec.right_margin),
                "header_distance_cm": fmt_len(sec.header_distance),
                "footer_distance_cm": fmt_len(sec.footer_distance),
            }
        )

    styles = []
    for style in doc.styles:
        if style.type in (1, 2):
            try:
                pf = style.paragraph_format
                styles.append(
                    {
                        "name": style.name,
                        "type": str(style.type),
                        "font": style_font(style),
                        "paragraph_format": {
                            "first_line_indent_cm": fmt_len(pf.first_line_indent),
                            "space_before_pt": pt(pf.space_before),
                            "space_after_pt": pt(pf.space_after),
                            "line_spacing": pf.line_spacing if isinstance(pf.line_spacing, (int, float)) else str(pf.line_spacing),
                            "line_spacing_rule": str(pf.line_spacing_rule),
                        },
                    }
                )
            except Exception:
                pass

    image_count = 0
    drawing_count = 0
    with ZipFile(path) as zf:
        names = zf.namelist()
        image_count = len([n for n in names if n.startswith("word/media/")])
        root = ET.fromstring(zf.read("word/document.xml"))
        drawing_count = len(root.findall(".//w:drawing", NS))

    summary = {
        "file": str(path),
        "paragraph_count": len(doc.paragraphs),
        "nonempty_paragraph_count": nonempty,
        "table_count": len(doc.tables),
        "image_count": image_count,
        "drawing_count": drawing_count,
        "sections": sections,
        "style_counts": style_counts.most_common(30),
        "heading_like": heading_like[:120],
        "tables_preview": [
            {
                "idx": t["idx"],
                "style": t["style"],
                "shape": [len(t["rows"]), len(t["rows"][0]) if t["rows"] else 0],
                "first_rows": t["rows"][:4],
            }
            for t in tables[:20]
        ],
        "styles": styles,
    }
    stem = path.stem
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{stem}_paragraphs.json").write_text(json.dumps(paragraphs, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{stem}_tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    text_lines = []
    for p in paragraphs:
        if p["text"].strip():
            text_lines.append(f"[{p['idx']:04d}]({p['style']}) {p['text']}")
    (out_dir / f"{stem}_text.txt").write_text("\n".join(text_lines), encoding="utf-8")
    return summary


def main():
    if len(sys.argv) < 3:
        print("usage: analyze_docx.py OUT_DIR DOCX [DOCX...]")
        raise SystemExit(2)
    out = Path(sys.argv[1])
    all_summaries = [extract_doc(Path(p), out) for p in sys.argv[2:]]
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2)[:12000])


if __name__ == "__main__":
    main()
