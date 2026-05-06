# pip install tabulate
from __future__ import annotations

from calendar import monthrange
from datetime import date, datetime
from tz_utils import local_now

from sqlmodel import Session, select
from tabulate import tabulate

from db_utils import AttendanceLog, FinanceEntry, HREmployee, LeaveRequest


def execute_monthly_payroll(month: int, year: int, db_session: Session) -> dict:
    """Calculate payroll and commit its finance cascade in one transaction."""
    _, days_in_month = monthrange(year, month)
    month_start = date(year, month, 1)
    month_end = date(year, month, days_in_month)

    employees = db_session.exec(
        select(HREmployee).where(HREmployee.is_active == True)  # noqa: E712
    ).all()

    if not employees:
        return {
            "markdown": "_No active employees found for payroll._",
            "total_payroll": 0.0,
            "employee_count": 0,
        }

    rows: list[dict] = []
    total_payout = 0.0

    for emp in employees:
        employee_id = getattr(emp, "employee_id", None)
        employee_name = getattr(emp, "full_name", "Unknown Employee")
        base_salary = float(
            getattr(emp, "base_salary", None)
            or getattr(emp, "salary", 0)
            or 0
        )
        daily_rate = base_salary / days_in_month if days_in_month else 0.0

        leave_records = db_session.exec(
            select(LeaveRequest).where(
                LeaveRequest.employee_id == employee_id,
                LeaveRequest.status == "Approved",
                LeaveRequest.is_paid_leave == False,  # noqa: E712
                LeaveRequest.start_date <= month_end,
                LeaveRequest.end_date >= month_start,
            )
        ).all()

        unpaid_leave_days = 0
        for leave in leave_records:
            overlap_start = max(leave.start_date, month_start)
            overlap_end = min(leave.end_date, month_end)
            unpaid_leave_days += (overlap_end - overlap_start).days + 1

        absent_days = db_session.exec(
            select(AttendanceLog).where(
                AttendanceLog.employee_id == employee_id,
                AttendanceLog.status == "Absent",
                AttendanceLog.date >= month_start,
                AttendanceLog.date <= month_end,
            )
        ).all()
        absent_count = len(absent_days)

        deductible_days = max(unpaid_leave_days, absent_count)
        deduction = round(daily_rate * deductible_days, 2)
        final_payout = round(max(base_salary - deduction, 0), 2)
        total_payout += final_payout

        rows.append(
            {
                "name": employee_name,
                "base_salary": base_salary,
                "deduct_days": deductible_days,
                "deduction": deduction,
                "final_payout": final_payout,
            }
        )

    table_data = [
        [
            row.get("name", "Unknown Employee"),
            f"${float(row.get('base_salary', 0.0)):,.2f}",
            f"{int(row.get('deduct_days', 0))} day(s)",
            f"-${float(row.get('deduction', 0.0)):,.2f}",
            f"**${float(row.get('final_payout', 0.0)):,.2f}**",
        ]
        for row in rows
    ]
    headers = ["Employee", "Base Salary", "Unpaid Days", "Deduction", "Final Payout"]
    md_table = tabulate(table_data, headers=headers, tablefmt="github")

    month_label = date(year, month, 1).strftime("%B %Y")
    markdown = (
        f"## Payroll Summary - {month_label}\n\n"
        f"{md_table}\n\n"
        f"---\n"
        f"**Total Company Payroll:** ${total_payout:,.2f}  \n"
        f"**Employees Processed:** {len(rows)}  \n"
        f"**Period:** {month_start} -> {month_end}"
    )

    finance_entry = FinanceEntry(
        entry_type="EXPENSE",
        amount=round(total_payout, 2),
        expense_category="Payroll",
        description=f"Monthly payroll run - {month_label} ({len(rows)} employees)",
        entry_date=local_now(),
        created_at=local_now(),
    )
    db_session.add(finance_entry)
    db_session.commit()

    pdf_rows = [
        [
            row["name"],
            f"${float(row['base_salary']):,.2f}",
            str(int(row["deduct_days"])),
            f"-${float(row['deduction']):,.2f}",
            f"${float(row['final_payout']):,.2f}",
        ]
        for row in rows
    ]
    try:
        from report_pdf_service import generate_report_pdf
        pdf_filename = generate_report_pdf(
            title=f"Monthly Payroll \u2014 {month_label}",
            columns=["Employee", "Base Salary", "Deduct Days", "Deduction", "Final Payout"],
            rows=pdf_rows,
            summary_lines=[
                f"Total Payroll: ${total_payout:,.2f}",
                f"Employees Processed: {len(rows)}",
            ],
        )
        file_url = f"/api/reports/{pdf_filename}" if pdf_filename else None
    except Exception:
        file_url = None
    return {
        "markdown": markdown,
        "total_payroll": round(total_payout, 2),
        "employee_count": len(rows),
        "rows": pdf_rows,
        "file_url": file_url,
    }