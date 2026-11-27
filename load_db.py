"""Validate, clean, and load the personalized Midstone 2 CSV data into SQLite.

The supplied CSVs are expected in ``data/raw``. Original files are never
modified. Clean copies are written to ``data/clean`` and the database is
created only when its destination does not already exist.
"""
from __future__ import annotations

import argparse
import csv
import os
import uuid
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Date,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    create_engine,
    event,
    inspect,
    text,
)


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "clean"
DATABASE_PATH = PROJECT_DIR / "data" / "midstone2.db"
EXPECTED_COLUMNS = {
    "regions": ["region_id", "region_name", "sales_head", "target_2024"],
    "customers": ["customer_id", "company_name", "country", "city", "region_id", "segment", "joined_on"],
    "products": ["product_id", "product_name", "category", "list_price"],
    "orders": ["order_id", "customer_id", "order_date", "status", "sales_channel", "total_amount"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "line_total"],
}
PRIMARY_KEYS = {
    "regions": "region_id",
    "customers": "customer_id",
    "products": "product_id",
    "orders": "order_id",
    "order_items": "order_item_id",
}
FOREIGN_KEYS = [
    ("customers", "region_id", "regions", "region_id"),
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
]
DATE_COLUMNS = {"customers": {"joined_on"}, "orders": {"order_date"}}
DECIMAL_COLUMNS = {
    "regions": {"target_2024"},
    "products": {"list_price"},
    "orders": {"total_amount"},
    "order_items": {"unit_price", "line_total"},
}
INTEGER_COLUMNS = {"order_items": {"order_item_id", "quantity"}}


def _parse_date(value: str, table: str, column: str) -> date:
    for date_format in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, date_format).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date in {table}.{column}: {value!r}")


def _convert(table: str, column: str, value: str) -> Any:
    if column in DATE_COLUMNS.get(table, set()):
        return _parse_date(value, table, column)
    if column in DECIMAL_COLUMNS.get(table, set()):
        try:
            return Decimal(value)
        except InvalidOperation as error:
            raise ValueError(f"Invalid decimal in {table}.{column}: {value!r}") from error
    if column in INTEGER_COLUMNS.get(table, set()):
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"Invalid integer in {table}.{column}: {value!r}") from error
    return value


def read_clean_csvs(raw_dir: Path = RAW_DIR) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, str]]]]:
    """Validate source files and return typed rows plus normalized CSV rows."""
    missing = [raw_dir / f"{table}.csv" for table in EXPECTED_COLUMNS if not (raw_dir / f"{table}.csv").is_file()]
    dictionary = raw_dir / "data_dictionary.md"
    if not dictionary.is_file():
        missing.append(dictionary)
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required Midstone 2 source file(s) missing:\n{paths}")

    typed: dict[str, list[dict[str, Any]]] = {}
    clean_csv: dict[str, list[dict[str, str]]] = {}
    for table, expected in EXPECTED_COLUMNS.items():
        path = raw_dir / f"{table}.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != expected:
                raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames!r}; expected {expected!r}")
            raw_rows = list(reader)

        seen: set[tuple[str, ...]] = set()
        seen_primary_keys: set[str] = set()
        rows: list[dict[str, Any]] = []
        csv_rows: list[dict[str, str]] = []
        for line_number, raw_row in enumerate(raw_rows, start=2):
            normalized = {column: (raw_row.get(column) or "").strip() for column in expected}
            blank_columns = [column for column, value in normalized.items() if not value]
            if blank_columns:
                raise ValueError(f"Blank required value(s) in {path} line {line_number}: {blank_columns}")

            # Deduplicate after trimming so whitespace variants cannot become
            # duplicate identifiers only after normalization.
            signature = tuple(normalized[column] for column in expected)
            if signature in seen:
                continue
            seen.add(signature)

            pk = normalized[PRIMARY_KEYS[table]]
            if pk in seen_primary_keys:
                raise ValueError(f"Duplicate primary key {pk!r} in {path} after cleaning")
            seen_primary_keys.add(pk)

            typed_row = {column: _convert(table, column, normalized[column]) for column in expected}
            for column in DATE_COLUMNS.get(table, set()):
                normalized[column] = typed_row[column].isoformat()
            rows.append(typed_row)
            csv_rows.append(normalized)
        typed[table] = rows
        clean_csv[table] = csv_rows

    customer_count = len(typed["customers"])
    if customer_count != 128:
        raise ValueError(f"Cleaned customer count is {customer_count}; expected 128. No rows were removed to force the count.")

    for child, fk, parent, pk in FOREIGN_KEYS:
        parent_keys = {row[pk] for row in typed[parent]}
        broken = sorted({row[fk] for row in typed[child]} - parent_keys)
        if broken:
            raise ValueError(f"Broken foreign key {child}.{fk} -> {parent}.{pk}: {len(broken)} value(s)")
    return typed, clean_csv


def build_metadata() -> MetaData:
    metadata = MetaData()
    regions = Table(
        "regions", metadata,
        Column("region_id", String(16), primary_key=True),
        Column("region_name", String(100), nullable=False),
        Column("sales_head", String(200), nullable=False),
        Column("target_2024", Numeric(14, 2), nullable=False),
    )
    customers = Table(
        "customers", metadata,
        Column("customer_id", String(16), primary_key=True),
        Column("company_name", String(255), nullable=False),
        Column("country", String(100), nullable=False),
        Column("city", String(150), nullable=False),
        Column("region_id", String(16), ForeignKey(regions.c.region_id), nullable=False),
        Column("segment", String(100), nullable=False),
        Column("joined_on", Date, nullable=False),
    )
    products = Table(
        "products", metadata,
        Column("product_id", String(16), primary_key=True),
        Column("product_name", String(255), nullable=False),
        Column("category", String(100), nullable=False),
        Column("list_price", Numeric(14, 2), nullable=False),
    )
    orders = Table(
        "orders", metadata,
        Column("order_id", String(16), primary_key=True),
        Column("customer_id", String(16), ForeignKey(customers.c.customer_id), nullable=False),
        Column("order_date", Date, nullable=False),
        Column("status", String(32), nullable=False),
        Column("sales_channel", String(64), nullable=False),
        Column("total_amount", Numeric(14, 2), nullable=False),
    )
    Table(
        "order_items", metadata,
        Column("order_item_id", Integer, primary_key=True),
        Column("order_id", String(16), ForeignKey(orders.c.order_id), nullable=False),
        Column("product_id", String(16), ForeignKey(products.c.product_id), nullable=False),
        Column("quantity", Integer, nullable=False),
        Column("unit_price", Numeric(14, 2), nullable=False),
        Column("line_total", Numeric(14, 2), nullable=False),
    )
    return metadata


def _sqlite_engine(url: str):
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def write_clean_csvs(clean_rows: dict[str, list[dict[str, str]]], clean_dir: Path = CLEAN_DIR) -> None:
    clean_dir.mkdir(parents=True, exist_ok=True)
    for table, rows in clean_rows.items():
        destination = clean_dir / f"{table}.csv"
        with destination.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=EXPECTED_COLUMNS[table])
            writer.writeheader()
            writer.writerows(rows)


def load_database(
    raw_dir: Path = RAW_DIR,
    database_path: Path = DATABASE_PATH,
    clean_dir: Path = CLEAN_DIR,
) -> dict[str, int]:
    """Validate all source data, then atomically create a constrained database."""
    typed_rows, clean_rows = read_clean_csvs(raw_dir)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if database_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing database: {database_path}")
    staged_path = database_path.with_name(f".{database_path.stem}.{uuid.uuid4().hex}.tmp.db")
    engine = _sqlite_engine(f"sqlite:///{staged_path.as_posix()}")
    metadata = build_metadata()
    try:
        with engine.begin() as connection:
            metadata.create_all(connection)
            for table in metadata.sorted_tables:
                connection.execute(table.insert(), typed_rows[table.name])
            for table_name, expected_rows in typed_rows.items():
                actual = connection.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar_one()
                if actual != len(expected_rows):
                    raise RuntimeError(f"Import count mismatch for {table_name}: {actual} != {len(expected_rows)}")
            fk_errors = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
            if fk_errors:
                raise RuntimeError(f"SQLite foreign_key_check reported {len(fk_errors)} violation(s)")
        engine.dispose()
        os.replace(staged_path, database_path)
        write_clean_csvs(clean_rows, clean_dir)
        return {name: len(rows) for name, rows in typed_rows.items()}
    except Exception:
        engine.dispose()
        if staged_path.exists():
            staged_path.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    args = parser.parse_args()
    counts = load_database(args.raw_dir, args.database, args.clean_dir)
    print("Created Midstone 2 SQLite database:", args.database)
    for name, count in counts.items():
        print(f"{name:12} {count:6} rows")


if __name__ == "__main__":
    main()
