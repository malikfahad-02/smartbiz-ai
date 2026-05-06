# pip install fpdf2
import os
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from datetime import datetime
from tz_utils import local_now

INVOICES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "invoices")
os.makedirs(INVOICES_DIR, exist_ok=True)

BUSINESS_NAME    = "SmartBiz AI"
BUSINESS_ADDRESS = "123 Enterprise Lane, Business City"
BUSINESS_EMAIL   = "billing@smartbizai.com"


def generate_invoice_pdf(
    sale_data: dict,
    customer_data: dict,
    items: list,  # list of dicts: {item_name, quantity, unit_price, subtotal}
) -> "str | None":
    """
    Generate a professional PDF invoice and save it to /invoices/.
    Returns the filename on success, or None on failure.
    Never raises -- exceptions are caught so the sale transaction is never rolled back.
    """
    try:
        sale_id  = sale_data.get("id", "N/A")
        date_str = local_now().strftime("%Y-%m-%d %H:%M PKT")
        filename = f"invoice_{sale_id}_{local_now().strftime('%Y%m%d%H%M%S')}.pdf"
        filepath = os.path.join(INVOICES_DIR, filename)

        subtotal         = float(sale_data.get("subtotal", 0))
        discount_applied = float(sale_data.get("discount_applied", 0))
        tax_amount       = float(sale_data.get("tax_amount", 0))
        grand_total      = float(sale_data.get("grand_total", 0))
        tax_rate         = float(sale_data.get("tax_rate", 0))

        cust_name    = customer_data.get("full_name", "Walk-in Customer")
        cust_email   = customer_data.get("email", "")
        cust_address = customer_data.get("address", "")

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Header
        pdf.set_font("Helvetica", "B", 22)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 12, BUSINESS_NAME, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 6, BUSINESS_ADDRESS, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(0, 6, BUSINESS_EMAIL, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        # Invoice meta
        pdf.set_fill_color(245, 245, 245)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 10, f"INVOICE #{sale_id}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, f"Date: {date_str}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        # Customer info
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 8, "Bill To:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, cust_name, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if cust_email:
            pdf.cell(0, 6, cust_email, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if cust_address:
            pdf.cell(0, 6, cust_address, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(6)

        # Items table header
        pdf.set_fill_color(30, 30, 30)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 10)
        col_widths = [75, 25, 40, 45]
        headers    = ["Item", "Qty", "Unit Price", "Subtotal"]
        for header, width in zip(headers, col_widths):
            pdf.cell(width, 9, header, border=0, fill=True)
        pdf.ln()

        # Items rows
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Helvetica", "", 10)
        row_fill = False
        for item in items:
            if row_fill:
                pdf.set_fill_color(250, 250, 250)
            else:
                pdf.set_fill_color(255, 255, 255)
            unit_p   = float(item.get("unit_price") or item.get("unit_cost") or 0)
            subtotal_v = float(item.get("subtotal") or (unit_p * int(item.get("quantity") or 0)))
            pdf.cell(col_widths[0], 8, str(item.get("item_name", "")),         fill=True)
            pdf.cell(col_widths[1], 8, str(item.get("quantity", "")),           fill=True)
            pdf.cell(col_widths[2], 8, f"${unit_p:.2f}",                        fill=True)
            pdf.cell(col_widths[3], 8, f"${subtotal_v:.2f}",                    fill=True)
            pdf.ln()
            row_fill = not row_fill
        pdf.ln(4)

        # Totals block
        label_x = 120
        value_w  = 65

        def total_row(label, value, bold=False):
            pdf.set_x(label_x)
            pdf.set_font("Helvetica", "B" if bold else "", 10)
            pdf.cell(50, 7, label)
            pdf.cell(value_w, 7, value, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        total_row("Subtotal:",           f"${subtotal:.2f}")
        total_row("Discount:",           f"-${discount_applied:.2f}")
        total_row(f"Tax ({tax_rate}%):", f"${tax_amount:.2f}")
        pdf.set_x(label_x)
        pdf.set_draw_color(30, 30, 30)
        pdf.line(label_x, pdf.get_y(), 190, pdf.get_y())
        pdf.ln(1)
        total_row("GRAND TOTAL:",        f"${grand_total:.2f}", bold=True)

        # Footer
        pdf.ln(10)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 6, "Thank you for your business! -- Generated by SmartBiz AI",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.output(filepath)
        return filename

    except Exception as e:
        print(f"[invoice_service] PDF generation failed for sale {sale_data.get('id')}: {e}")
        return None
