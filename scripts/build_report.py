"""
Build the ZOSIMA submission PDF from docs/CAPSTONE_REPORT.md.

A small, dependency-light Markdown -> ReportLab renderer is used so the report
can be regenerated without Pandoc or LaTeX.
"""
from __future__ import annotations

import json
import re
import sys
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_tokens() -> dict:
    path = ROOT / "reports" / "pipeline_summary.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    best = data.get("best_metrics", {})
    target = data.get("target", {})
    ethics = data.get("ethics_audit", {})
    dask = data.get("dask_demo", {})
    return {
        "{{BEST_MODEL}}": str(data.get("best_model", "rf_smote")),
        "{{BEST_F1}}": f"{best.get('f1', 0):.3f}",
        "{{BEST_ACCURACY}}": f"{best.get('accuracy', 0):.3f}",
        "{{BEST_PRECISION}}": f"{best.get('precision', 0):.3f}",
        "{{BEST_RECALL}}": f"{best.get('recall', 0):.3f}",
        "{{BEST_ROC_AUC}}": f"{best.get('roc_auc', 0):.3f}",
        "{{POSITIVE_RATE}}": f"{target.get('positive_rate', 0) * 100:.1f}%",
        "{{TARGET_THRESHOLD}}": str(target.get("spend_threshold", 0)),
        "{{CUTOFF_DATE}}": str(target.get("cutoff_date", "2026-06-30")),
        "{{OUTCOME_END}}": str(target.get("outcome_end_date", "2026-07-30")),
        "{{VALIDATION_PASSED}}": str(data.get("validation_passed", True)).lower(),
        "{{PROFILE_ENGINE}}": str(data.get("profile_engine", "pandas-fallback")),
        "{{DASK_ENGINE}}": str(dask.get("engine", "dask")),
        "{{DASK_ROWS}}": f"{dask.get('rows', 0):,}",
        "{{LEAKAGE_DETECTED}}": (
            f"{target.get('leakage_column_added', 'future_order_flag')} "
            "(detected in audit test; excluded from model features)"
        ),
        "{{SEED}}": str(data.get("seed", 42)),
        "{{VERSION}}": str(data.get("version", "v1.0")),
    }


def inline(text: str) -> str:
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font face="Courier" size="8">\1</font>', text)
    return text


def build_styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(
        "DVTitle", parent=ss["Title"], fontSize=24, textColor=colors.black,
        spaceAfter=18,
    ))
    ss.add(ParagraphStyle(
        "DVH1", parent=ss["Heading1"], fontSize=16, textColor=colors.black,
        spaceBefore=16, spaceAfter=8,
    ))
    ss.add(ParagraphStyle(
        "DVH2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.black,
        spaceBefore=12, spaceAfter=6,
    ))
    ss.add(ParagraphStyle(
        "DVBody", parent=ss["BodyText"], fontSize=9.5, leading=14, alignment=TA_JUSTIFY,
        spaceAfter=7, textColor=colors.black,
    ))
    ss.add(ParagraphStyle(
        "DVBullet", parent=ss["BodyText"], fontSize=9.5, leading=13, leftIndent=14,
        bulletIndent=4, spaceAfter=3, textColor=colors.black,
    ))
    ss.add(ParagraphStyle(
        "DVCaption", parent=ss["BodyText"], fontSize=8.5, leading=11,
        textColor=colors.black, alignment=1, spaceAfter=12,
    ))
    ss.add(ParagraphStyle(
        "DVCode", parent=ss["Code"], fontSize=8, leading=10.5,
        backColor=colors.white, borderPadding=6, textColor=colors.black,
    ))
    return ss


def render_markdown(md_path: Path, output_path: Path) -> None:
    tokens = load_tokens()
    raw = md_path.read_text(encoding="utf-8")
    for key, value in tokens.items():
        raw = raw.replace(key, value)
    lines = raw.splitlines()
    styles = build_styles()
    story = []
    i = 0
    available_width = A4[0] - 4 * cm

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if stripped == "---":
            story.append(PageBreak())
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            story.append(Preformatted("\n".join(code_lines), styles["DVCode"]))
            story.append(Spacer(1, 6))
            continue

        image_match = re.match(r"!\[(.*?)\]\((.+?)\)", stripped)
        if image_match:
            caption, rel = image_match.groups()
            img_path = ROOT / rel
            if img_path.exists():
                from PIL import Image as PILImage

                with PILImage.open(img_path) as im:
                    w, h = im.size
                scale = min(available_width / w, 9.5 * cm / h, 1.0)
                story.append(Image(str(img_path), width=w * scale, height=h * scale))
                story.append(Paragraph(inline(caption), styles["DVCaption"]))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = []
            for ti, tl in enumerate(table_lines):
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if ti == 1 and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    continue
                rows.append([Paragraph(inline(c), styles["DVBullet"]) for c in cells])
            if rows:
                ncols = max(len(r) for r in rows)
                col_width = available_width / ncols
                tbl = Table(rows, colWidths=[col_width] * ncols, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                    ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.black),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]))
                story.append(tbl)
                story.append(Spacer(1, 9))
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(inline(stripped[2:]), styles["DVTitle"]))
        elif stripped.startswith("## "):
            story.append(Paragraph(inline(stripped[3:]), styles["DVH1"]))
        elif stripped.startswith("### "):
            story.append(Paragraph(inline(stripped[4:]), styles["DVH2"]))
        elif stripped.startswith("- ") or re.match(r"^\d+\.\s", stripped):
            text = re.sub(r"^[-]\s", "", stripped)
            text = re.sub(r"^\d+\.\s", "", text)
            story.append(Paragraph("• " + inline(text), styles["DVBullet"]))
        elif not stripped:
            story.append(Spacer(1, 4))
        else:
            story.append(Paragraph(inline(stripped), styles["DVBody"]))
        i += 1

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.black)
        canvas.drawString(
            2 * cm, 1.1 * cm,
            "Utkarsh Verma (2601060046) · CampusMart Capstone · AML001 · Synthetic data · Seed 42",
        )
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="CampusMart AI-Ready Data Engineering & Visualization Capstone",
        author="AML001 Capstone Team",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    source = ROOT / "docs" / "CAPSTONE_REPORT.md"
    target = ROOT / "docs" / "CAPSTONE_REPORT.pdf"
    render_markdown(source, target)
    print(f"Wrote {target}")
