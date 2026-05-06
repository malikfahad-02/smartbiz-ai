"""report_service.py — Generic PDF report generator for SmartBiz AI."""
from __future__ import annotations
import os
from datetime import datetime
from tz_utils import local_now
from fpdf import FPDF

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


def generate_table_pdf(title: str, content: str) -> str | None:
    """Convert a markdown/text report string to a downloadable PDF.

    Returns the filename (not full path) on success, or None on failure.
    Never raises — PDF failure must not break the chat response.
    """
    try:
        filename = f"report_{local_now().strftime('%Y%m%d%H%M%S')}.pdf"
        filepath = os.path.join(REPORTS_DIR, filename)

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Title block
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(120, 120, 120)
        pdf.cell(
            0, 6,
            f"Generated: {local_now().strftime('%Y-%m-%d %H:%M PKT')}",
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.ln(4)

        # Content — render line by line, respecting markdown heading levels
        for line in content.split("\n"):
            stripped = line.lstrip("#").strip()
            if not stripped:
                pdf.ln(3)
                continue
            if line.startswith("###"):
                pdf.set_font("Helvetica", "B", 11)
                pdf.set_text_color(30, 30, 30)
                pdf.cell(0, 8, stripped, new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Courier", "", 8)
                pdf.set_text_color(50, 50, 50)
            elif line.startswith("##"):
                pdf.set_font("Helvetica", "B", 13)
                pdf.set_text_color(20, 20, 20)
                pdf.cell(0, 9, stripped, new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Courier", "", 8)
                pdf.set_text_color(50, 50, 50)
            elif line.startswith("#"):
                pdf.set_font("Helvetica", "B", 15)
                pdf.set_text_color(10, 10, 10)
                pdf.cell(0, 10, stripped, new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Courier", "", 8)
                pdf.set_text_color(50, 50, 50)
            else:
                pdf.set_font("Courier", "", 8)
                pdf.set_text_color(50, 50, 50)
                # Strip markdown bold markers that fpdf can't render
                clean = stripped.replace("**", "")
                pdf.multi_cell(0, 5, clean, new_x="LMARGIN", new_y="NEXT")

        pdf.output(filepath)
        return filename
    except Exception as exc:
        print(f"[report_service] PDF generation failed: {exc}")
        return None
