"""End-to-end pipeline: scrape -> clean -> load into SQLite -> run queries
-> demonstrate pandas read_sql / merge equivalence.

Run with: python -m data_pipeline.main
"""
from pathlib import Path

import pandas as pd

from data_pipeline.pipeline import scrape_all
from data_pipeline.clean import clean_books
from data_pipeline.database import build_database
from data_pipeline.queries import run_queries
from data_pipeline.compare import read_sql_examples, verify_join_equivalence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
QUERY_RESULTS_DIR = DATA_DIR / "query_results"
DB_PATH = DATA_DIR / "books.db"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    QUERY_RESULTS_DIR.mkdir(exist_ok=True)

    print("Scraping books.toscrape.com ...")
    raw_books = scrape_all()
    print(f"Scraped {len(raw_books)} raw book records.")
    pd.DataFrame(raw_books).to_csv(DATA_DIR / "books_raw.csv", index=False)

    print("\nCleaning and type-converting fields ...")
    clean_df, report = clean_books(raw_books)
    print("Cleaning report:", report)
    clean_df.to_csv(DATA_DIR / "books_clean.csv", index=False)
    print(f"Clean dataset: {len(clean_df)} rows.")

    print(f"\nBuilding SQLite database at {DB_PATH} ...")
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = build_database(clean_df, DB_PATH)

    print("\nRunning demonstration SQL queries ...")
    run_queries(conn, output_dir=QUERY_RESULTS_DIR)

    print("\n--- pandas read_sql examples ---")
    distinct_categories_df, midrange_price_df = read_sql_examples(conn)
    print("\ndistinct_categories via pd.read_sql:")
    print(distinct_categories_df.to_string(index=False))
    print("\nmidrange_price_books via pd.read_sql (first 5 rows):")
    print(midrange_price_df.head().to_string(index=False))

    print("\n--- SQL JOIN vs pandas pd.merge equivalence check (side by side) ---")
    is_equal, sql_sorted, pandas_sorted, side_by_side = verify_join_equivalence(conn)
    print(side_by_side.to_string(index=False))
    print(f"\nSQL result and pd.merge result identical: {is_equal}")
    side_by_side.to_csv(QUERY_RESULTS_DIR / "join_sql_vs_pandas_comparison.csv", index=False)

    conn.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
