
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class SQLResult:
    columns: List[str]
    rows: List[List]
    error: Optional[str] = None
    rowcount: int = 0
    execution_plan: Optional[str] = None


class SQLiteTool:

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite DB not found: {self.db_path}")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def describe(self) -> str:
        X = self.conn.execute(
            """
            SELECT name, sql FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        )
        rows = X.fetchall()
        return "\n".join(f"{row['name']}: {row['sql']}" for row in rows if row["sql"])

    def execute(self, sql: str) -> SQLResult:
        sql_stripped = sql.strip()
        if not sql_stripped:
            return SQLResult(columns=[], rows=[], error="Empty SQL provided")
        if ";" in sql_stripped.strip().rstrip(";"):
            return SQLResult(columns=[], rows=[], error="Multiple statements are blocked")

        try:
            X = self.conn.execute(sql_stripped)
            fetched = X.fetchall()
            columns = [col[0] for col in X.description] if X.description else []
            rows = [list(row) for row in fetched]
            return SQLResult(
                columns=columns,
                rows=rows,
                rowcount=len(rows),
            )
        except sqlite3.Error as exc:
            return SQLResult(columns=[], rows=[], error=str(exc))

    def table_schema(self, table_name: str) -> str:
        Y = self.conn.execute(f"PRAGMA table_info('{table_name}')")
        cols = Y.fetchall()
        if not cols:
            return f"{table_name}: <missing>"
        parts = [f"{col['name']} ({col['type']})" for col in cols]
        return f"{table_name}: " + ", ".join(parts)

    def full_schema_overview(self) -> str:
        tables = [
            "Orders",
            "Order Details",
            "Products",
            "Customers",
            "Categories",
            "orders",
            "order_items",
            "products",
            "customers",
            "categories",
        ]
        overview = [self.table_schema(tbl) for tbl in tables]
        return "\n".join(overview)

