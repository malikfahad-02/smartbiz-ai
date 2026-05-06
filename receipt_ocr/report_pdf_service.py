"""report_pdf_service.py — General-purpose PDF report generator for SmartBiz AI.

Requires: fpdf2 >= 2.7  (pip install fpdf2)
"""
from __future__ import annotations
import os
from datetime import datetime
from tz_utils import local_now
from fpdf import FPDF
from fpdf.enums import XPos, YPos

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

BUSINESS_NAME = "SmartBiz AI"


def _safe(text: str) -> str:
    """Replace characters that can't be represented in the built-in font set."""
    replacements = {
        "\u2014": "--", "\u2013": "-",
        "\u2019": "'",  "\u2018": "'",
        "\u201c": '"',  "\u201d": '"',
        "\u2022": "*",  "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Strip any remaining non-latin-1 characters to avoid encoding errors
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_report_pdf(
    title: str,
    columns: list[str],
    rows: list[list],
    summary_lines: list[str] | None = None,
) -> str | None:
    """Generate a formatted PDF table report and save it to REPORTS_DIR.

    Returns the filename on success, or None on failure.
    """
    try:
        timestamp  = local_now().strftime("%Y%m%d%H%M%S")
        safe_title = title.replace(" ", "_").replace("/", "-").replace("\u2014", "--")[:40]
        filename   = f"report_{safe_title}_{timestamp}.pdf"
        filepath   = os.path.join(REPORTS_DIR, filename)
        date_str   = local_now().strftime("%Y-%m-%d %H:%M PKT")

        # Use landscape for wide tables
        orientation = "L" if len(columns) > 6 else "P"
        pdf = FPDF(orientation=orientation)
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # ── Header ────────────────────────────────────────────────────────────
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 10, _safe(BUSINESS_NAME), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(120, 120, 120)
        pdf.cell(0, 5, _safe(f"Generated: {date_str}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

        # ── Report title banner ───────────────────────────────────────────────
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 30)
        pdf.set_fill_color(240, 244, 255)
        pdf.cell(0, 10, _safe(title), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        if not rows:
            pdf.set_font("Helvetica", "I", 10)
            pdf.set_text_color(150, 150, 150)
            pdf.cell(0, 8, "No data available for this report.",
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.output(filepath)
            return filename

        # ── Table layout ──────────────────────────────────────────────────────
        page_width = pdf.w - pdf.l_margin - pdf.r_margin
        num_cols   = max(len(columns), 1)
        col_w      = page_width / num_cols

        def _print_header() -> None:
            pdf.set_fill_color(30, 30, 80)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8)
            for col in columns:
                pdf.cell(col_w, 8, _safe(str(col))[:20], fill=True)
            pdf.ln()

        _print_header()

        row_fill = False
        for row in rows:
            if pdf.get_y() > pdf.h - 30:
                pdf.add_page()
                _print_header()
            pdf.set_fill_color(248, 248, 255 if row_fill else 255)
            pdf.set_text_color(30, 30, 30)
            pdf.set_font("Helvetica", "", 8)
            for cell in row:
                pdf.cell(col_w, 7, _safe(str(cell if cell is not None else "—"))[:28], fill=True)
            pdf.ln()
            row_fill = not row_fill

        # ── Summary lines ─────────────────────────────────────────────────────
        if summary_lines:
            pdf.ln(4)
            pdf.set_draw_color(180, 180, 200)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(30, 30, 80)
            for line in summary_lines:
                pdf.cell(0, 7, _safe(str(line)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # ── Footer ────────────────────────────────────────────────────────────
        pdf.ln(6)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(170, 170, 170)
        pdf.cell(0, 5, _safe("SmartBiz AI -- Confidential Business Report"),
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.output(filepath)
        return filename

    except Exception as exc:
        print(f"[report_pdf_service] PDF generation failed for '{title}': {exc}")
        return None
