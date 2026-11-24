"""Olist table layout (same names and columns as the Kaggle dataset) and a CSV -> SQLite loader."""
import csv
import sqlite3
from pathlib import Path

# table name -> (csv file name, [(column, sqlite type)])
OLIST = {
    "customers": ("olist_customers_dataset.csv", [
        ("customer_id", "TEXT"), ("customer_unique_id", "TEXT"), ("customer_zip_code_prefix", "INTEGER"),
        ("customer_city", "TEXT"), ("customer_state", "TEXT")]),
    "geolocation": ("olist_geolocation_dataset.csv", [
        ("geolocation_zip_code_prefix", "INTEGER"), ("geolocation_lat", "REAL"), ("geolocation_lng", "REAL"),
        ("geolocation_city", "TEXT"), ("geolocation_state", "TEXT")]),
    "order_items": ("olist_order_items_dataset.csv", [
        ("order_id", "TEXT"), ("order_item_id", "INTEGER"), ("product_id", "TEXT"), ("seller_id", "TEXT"),
        ("shipping_limit_date", "TEXT"), ("price", "REAL"), ("freight_value", "REAL")]),
    "order_payments": ("olist_order_payments_dataset.csv", [
        ("order_id", "TEXT"), ("payment_sequential", "INTEGER"), ("payment_type", "TEXT"),
        ("payment_installments", "INTEGER"), ("payment_value", "REAL")]),
    "order_reviews": ("olist_order_reviews_dataset.csv", [
        ("review_id", "TEXT"), ("order_id", "TEXT"), ("review_score", "INTEGER"), ("review_comment_title", "TEXT"),
        ("review_comment_message", "TEXT"), ("review_creation_date", "TEXT"), ("review_answer_timestamp", "TEXT")]),
    "orders": ("olist_orders_dataset.csv", [
        ("order_id", "TEXT"), ("customer_id", "TEXT"), ("order_status", "TEXT"), ("order_purchase_timestamp", "TEXT"),
        ("order_approved_at", "TEXT"), ("order_delivered_carrier_date", "TEXT"),
        ("order_delivered_customer_date", "TEXT"), ("order_estimated_delivery_date", "TEXT")]),
    "products": ("olist_products_dataset.csv", [
        ("product_id", "TEXT"), ("product_category_name", "TEXT"), ("product_name_lenght", "INTEGER"),
        ("product_description_lenght", "INTEGER"), ("product_photos_qty", "INTEGER"), ("product_weight_g", "REAL"),
        ("product_length_cm", "REAL"), ("product_height_cm", "REAL"), ("product_width_cm", "REAL")]),
    "sellers": ("olist_sellers_dataset.csv", [
        ("seller_id", "TEXT"), ("seller_zip_code_prefix", "INTEGER"), ("seller_city", "TEXT"), ("seller_state", "TEXT")]),
    "product_category_name_translation": ("product_category_name_translation.csv", [
        ("product_category_name", "TEXT"), ("product_category_name_english", "TEXT")]),
}


def _convert(value, sql_type):
    if value is None or value == "":
        return None
    if sql_type == "INTEGER":
        try:
            return int(float(value))
        except ValueError:
            return None
    if sql_type == "REAL":
        try:
            return float(value)
        except ValueError:
            return None
    return value


def load_csv_dir(csv_dir: Path, db_path: Path) -> dict:
    """Load the Kaggle CSV files into one SQLite file. Returns {table: row_count}."""
    csv_dir, db_path = Path(csv_dir), Path(db_path)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    counts = {}
    for table, (fname, cols) in OLIST.items():
        path = csv_dir / fname
        if not path.exists():
            print(f"  skipped {table}: {fname} not found")
            continue
        con.execute(f"CREATE TABLE {table} (" + ", ".join(f"{c} {t}" for c, t in cols) + ")")
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            batch = []
            for row in reader:
                batch.append(tuple(_convert(row.get(c), t) for c, t in cols))
                if len(batch) >= 20000:
                    con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})", batch)
                    batch = []
            if batch:
                con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})", batch)
        counts[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {counts[table]} rows")
    con.commit()
    con.close()
    return counts
