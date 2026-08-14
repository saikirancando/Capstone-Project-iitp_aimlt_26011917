"""Read query results back into pandas, and reproduce the JOIN query with
pd.merge on in-memory DataFrames (no SQL) to show the two approaches agree.
"""
import pandas as pd

from data_pipeline.queries import QUERIES


def read_sql_examples(conn):
    """Read back two query results as pandas DataFrames via pd.read_sql."""
    distinct_categories_df = pd.read_sql(QUERIES["distinct_categories"], conn)
    midrange_price_df = pd.read_sql(QUERIES["midrange_price_books"], conn)
    return distinct_categories_df, midrange_price_df


def top_n_per_category_via_merge(conn, n=10):
    """Reproduce the 'top N highest-rated books per category' JOIN query
    using pd.merge on in-memory DataFrames instead of SQL."""
    books_df = pd.read_sql("SELECT * FROM books", conn)
    categories_df = pd.read_sql("SELECT * FROM categories", conn)

    merged = pd.merge(books_df, categories_df, on="category_id", how="inner")
    merged = merged.sort_values(
        ["category_name", "rating", "price_gbp", "title"],
        ascending=[True, False, True, True],
    )
    top_n = (
        merged.groupby("category_name", group_keys=False)
        .head(n)[["category_name", "title", "rating", "price_gbp"]]
        .reset_index(drop=True)
    )
    return top_n


def verify_join_equivalence(conn, n=10):
    """Compare the SQL JOIN/window-function result against the pd.merge
    reproduction. Returns (is_equal, sql_df, pandas_df, side_by_side):
    the first two are sorted identically so they line up row-for-row;
    `side_by_side` places both next to each other (with a per-row `match`
    flag) for direct visual comparison."""
    sql_result = pd.read_sql(QUERIES["top10_per_category_join"], conn)
    pandas_result = top_n_per_category_via_merge(conn, n=n)

    sort_cols = ["category_name", "rating", "price_gbp", "title"]
    sort_order = [True, False, True, True]
    sql_sorted = sql_result[sort_cols].sort_values(sort_cols, ascending=sort_order).reset_index(drop=True)
    pandas_sorted = pandas_result[sort_cols].sort_values(sort_cols, ascending=sort_order).reset_index(drop=True)

    is_equal = sql_sorted.equals(pandas_sorted)

    side_by_side = pd.concat(
        [sql_sorted.add_suffix("_sql"), pandas_sorted.add_suffix("_pandas")], axis=1
    )
    side_by_side["match"] = (
        side_by_side[[c for c in side_by_side.columns if c.endswith("_sql")]].values
        == side_by_side[[c for c in side_by_side.columns if c.endswith("_pandas")]].values
    ).all(axis=1)

    return is_equal, sql_sorted, pandas_sorted, side_by_side
