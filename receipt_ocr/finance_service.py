# pip install tabulate
from __future__ import annotations

from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime
from tz_utils import local_now

from sqlmodel import Session, select
from tabulate import tabulate

from db_utils import FinanceEntry


def generate_profit_and_loss(month: int, year: int, db_session: Session) -> dict:
    """Generate a P&L report dict with 'markdown' and 'table_data' keys."""
    _, days_in_month = monthrange(year, month)
    month_start = date(year, month, 1)
    month_end = date(year, month, days_in_month)
    month_label = month_start.strftime("%B %Y")

    month_start_dt = datetime(year, month, 1)
    if month == 12:
        next_month_dt = datetime(year + 1, 1, 1)
    else:
        next_month_dt = datetime(year, month + 1, 1)

    all_entries = db_session.exec(
        select(FinanceEntry).where(
            FinanceEntry.created_at >= month_start_dt,
            FinanceEntry.created_at < next_month_dt,
        )
    ).all()

    revenue_entries = [entry for entry in all_entries if entry.entry_type == "REVENUE"]
    total_revenue = sum(float(entry.amount or 0.0) for entry in revenue_entries)

    revenue_by_cat: dict[str, float] = defaultdict(float)
    for entry in revenue_entries:
        category = entry.expense_category or "General Revenue"
        revenue_by_cat[category] += float(entry.amount or 0.0)

    expense_entries = [entry for entry in all_entries if entry.entry_type == "EXPENSE"]
    total_expenses = sum(float(entry.amount or 0.0) for entry in expense_entries)

    expenses_by_cat: dict[str, float] = defaultdict(float)
    for entry in expense_entries:
        category = entry.expense_category or "General Expense"
        expenses_by_cat[category] += float(entry.amount or 0.0)

    net_profit = total_revenue - total_expenses
    margin_pct = (net_profit / total_revenue * 100) if total_revenue > 0 else 0.0
    is_profit = net_profit >= 0

    revenue_rows = [
        [category, f"${amount:,.2f}"]
        for category, amount in sorted(revenue_by_cat.items(), key=lambda item: -item[1])
    ]
    revenue_rows.append(["**TOTAL REVENUE**", f"**${total_revenue:,.2f}**"])
    revenue_table = tabulate(revenue_rows, headers=["Revenue Source", "Amount"], tablefmt="github")

    expense_rows = [
        [
            category,
            f"${amount:,.2f}",
            f"{(amount / total_expenses * 100):.1f}%" if total_expenses > 0 else "-",
        ]
        for category, amount in sorted(expenses_by_cat.items(), key=lambda item: -item[1])
    ]
    expense_rows.append(["**TOTAL EXPENSES**", f"**${total_expenses:,.2f}**", "**100%**"])
    expense_table = tabulate(
        expense_rows,
        headers=["Expense Category", "Amount", "% of Expenses"],
        tablefmt="github",
    )

    profit_label = "NET PROFIT" if is_profit else "NET LOSS"
    net_sign = "+" if is_profit else "-"
    summary_table = tabulate(
        [
            ["Gross Revenue", f"${total_revenue:,.2f}"],
            ["Total Expenses", f"-${total_expenses:,.2f}"],
            [profit_label, f"**{net_sign}${abs(net_profit):,.2f}**"],
            ["Net Margin", f"{margin_pct:.1f}%"],
        ],
        headers=["Metric", "Value"],
        tablefmt="github",
    )

    no_data_note = "\n> No financial entries found for this period.\n" if not all_entries else ""
    markdown = (
        f"## Profit & Loss Report - {month_label}\n"
        f"{no_data_note}\n"
        f"### Revenue\n{revenue_table}\n\n"
        f"### Expenses (by Category)\n{expense_table}\n\n"
        f"### Summary\n{summary_table}\n\n"
        f"---\n"
        f"**Period:** {month_start} -> {month_end}  \n"
        f"_Report generated: {local_now().strftime('%Y-%m-%d %H:%M PKT')}_"
    )
    pl_rows = (
        [[cat, "Revenue", f"${amt:,.2f}"] for cat, amt in sorted(revenue_by_cat.items(), key=lambda x: -x[1])]
        + [[cat, "Expense", f"${amt:,.2f}"] for cat, amt in sorted(expenses_by_cat.items(), key=lambda x: -x[1])]
    )
    table_data = {
        "title": f"Profit & Loss \u2014 {month_label}",
        "columns": ["Category", "Type", "Amount"],
        "rows": pl_rows,
        "summary_lines": [
            f"Total Revenue: ${total_revenue:,.2f}",
            f"Total Expenses: ${total_expenses:,.2f}",
            f"{'Net Profit' if net_profit >= 0 else 'Net Loss'}: ${abs(net_profit):,.2f}",
            f"Net Margin: {margin_pct:.1f}%",
        ],
    }
    try:
        from report_pdf_service import generate_report_pdf
        pdf_filename = generate_report_pdf(
            title=table_data["title"],
            columns=table_data["columns"],
            rows=pl_rows,
            summary_lines=table_data["summary_lines"],
        )
        file_url = f"/api/reports/{pdf_filename}" if pdf_filename else None
    except Exception:
        file_url = None
    return {"markdown": markdown, "table_data": table_data, "file_url": file_url}


def get_top_products(db_session, limit: int = 10) -> list[dict]:
    """
    Aggregates sale_records by item_name and returns the top N products
    ranked by total revenue, with each product's percentage of grand total.

    Revenue per row: grand_total if non-null & > 0, else unit_price * quantity_sold.
    Returns empty list if no sale records exist.
    """
    from sqlalchemy import case, func
    from sqlmodel import select
    from database_agent import SaleRecord

    # Revenue per row: grand_total if non-null & > 0, else unit_price * qty
    revenue_expr = func.coalesce(
        case(
            (SaleRecord.grand_total > 0, SaleRecord.grand_total),
            else_=None,
        ),
        SaleRecord.unit_price * SaleRecord.quantity_sold,
        0.0,
    )

    results = db_session.exec(
        select(
            SaleRecord.item_name,
            func.sum(revenue_expr).label("total_revenue"),
            func.sum(SaleRecord.quantity_sold).label("total_qty"),
        )
        .where(SaleRecord.item_name.isnot(None))
        .where(SaleRecord.item_name != "")
        .group_by(SaleRecord.item_name)
        .order_by(func.sum(revenue_expr).desc())
        .limit(limit)
    ).all()

    if not results:
        return []

    # Grand total across ALL products (not just top N) for accurate percentages
    grand_total_row = db_session.exec(
        select(func.sum(revenue_expr).label("grand_total"))
    ).one_or_none()

    grand_total = float(grand_total_row[0] or 0) if grand_total_row else 0.0

    output = []
    for row in results:
        total_rev  = float(row.total_revenue or 0)
        percentage = round((total_rev / grand_total * 100), 1) if grand_total > 0 else 0.0
        output.append({
            "item_name":     row.item_name,
            "total_revenue": round(total_rev, 2),
            "total_qty":     int(row.total_qty or 0),
            "percentage":    percentage,
        })

    return output