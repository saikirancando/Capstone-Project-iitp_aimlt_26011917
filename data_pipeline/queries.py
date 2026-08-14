"""Demonstration SQL queries against the books/categories database.

Collectively these cover SELECT/WHERE, ORDER BY, LIMIT, DISTINCT, IN,
BETWEEN, and JOIN (the last two queries also join books to categories).
Tie-breaking always falls through to `title` so results are deterministic
and reproducible with an equivalent pandas computation (see compare.py).
"""
import pandas as pd

QUERIES = {
    # SELECT / WHERE, ORDER BY, LIMIT
    "top10_expensive_in_stock": """
        SELECT title, price_gbp, rating
        FROM books
        WHERE in_stock = 1
        ORDER BY price_gbp DESC, title ASC
        LIMIT 10;
    """,
    # DISTINCT
    "distinct_categories": """
        SELECT DISTINCT category_name
        FROM categories
        ORDER BY category_name;
    """,
    # IN
    "top_rated_books": """
        SELECT title, rating, price_gbp
        FROM books
        WHERE rating IN (4, 5)
        ORDER BY rating DESC, price_gbp ASC, title ASC;
    """,
    # BETWEEN
    "midrange_price_books": """
        SELECT title, price_gbp
        FROM books
        WHERE price_gbp BETWEEN 20 AND 40
        ORDER BY price_gbp ASC, title ASC;
    """,
    # JOIN (+ window function): top 10 highest-rated books per category
    "top10_per_category_join": """
        SELECT category_name, title, rating, price_gbp
        FROM (
            SELECT
                c.category_name AS category_name,
                b.title AS title,
                b.rating AS rating,
                b.price_gbp AS price_gbp,
                ROW_NUMBER() OVER (
                    PARTITION BY c.category_name
                    ORDER BY b.rating DESC, b.price_gbp ASC, b.title ASC
                ) AS rn
            FROM books b
            JOIN categories c ON b.category_id = c.category_id
        )
        WHERE rn <= 10
        ORDER BY category_name ASC, rn ASC;
    """,
    # JOIN + GROUP BY: per-category summary (bonus aggregate demo)
    "category_summary_join": """
        SELECT
            c.category_name AS category_name,
            COUNT(*) AS n_books,
            ROUND(AVG(b.price_gbp), 2) AS avg_price_gbp,
            ROUND(AVG(b.rating), 2) AS avg_rating
        FROM books b
        JOIN categories c ON b.category_id = c.category_id
        GROUP BY c.category_name
        ORDER BY n_books DESC, category_name ASC;
    """,
}


def run_queries(conn, output_dir=None):
    """Execute every query in QUERIES, print each result, and (if output_dir
    is given) save the query string (.sql) and its output (.csv)."""
    results = {}
    for name, sql in QUERIES.items():
        df = pd.read_sql(sql, conn)
        results[name] = df
        print(f"\n--- {name} ---\n{sql.strip()}\n")
        print(df.to_string(index=False))
        if output_dir:
            (output_dir / f"{name}.sql").write_text(sql.strip() + "\n")
            df.to_csv(output_dir / f"{name}.csv", index=False)
    return results
