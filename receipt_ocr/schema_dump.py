"""
schema_dump.py -- Live PostgreSQL schema introspection for SmartBiz AI.

Usage:
    cd D:/FYP/receipt_ocr
    python schema_dump.py
"""
from __future__ import annotations

from sqlalchemy import inspect, text
from database_agent import engine

SECTION = "=" * 64

def dump_schema() -> None:
    inspector = inspect(engine)
    table_names = sorted(inspector.get_table_names())

    print(f"\n{SECTION}")
    print(f"  SmartBiz AI -- Live Database Schema")
    print(f"  {engine.url}")
    print(f"{SECTION}\n")

    for table in table_names:
        cols = inspector.get_columns(table)
        pk_info = inspector.get_pk_constraint(table); pk_cols = set(pk_info.get("constrained_columns", []) if isinstance(pk_info, dict) else [])
        fks  = {fk["constrained_columns"][0]: fk["referred_table"]
                for fk in inspector.get_foreign_keys(table)
                if fk["constrained_columns"]}

        print(f"## {table}")
        print(f"{'  Column':<28} {'Type':<20} {'PK':<5} {'FK'}")
        print(f"  {'-'*65}")
        for col in cols:
            name     = col["name"]
            ctype    = str(col["type"])
            is_pk    = "Y" if name in pk_cols else ""
            fk_ref   = f"-> {fks[name]}" if name in fks else ""
            nullable = "" if col.get("nullable", True) else " NOT NULL"
            print(f"  {name:<28} {ctype:<20} {is_pk:<5} {fk_ref}{nullable}")
        print()

    print(f"{SECTION}")
    print("  Row Counts")
    print(f"{SECTION}")
    with engine.connect() as conn:
        for table in table_names:
            try:
                count = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar()
                print(f"  {table:<35} {count:>8} rows")
            except Exception as exc:
                print(f"  {table:<35} ERROR: {exc}")
    print()


if __name__ == "__main__":
    dump_schema()
