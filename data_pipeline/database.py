"""Create the normalized SQLite schema and load cleaned book data into it.

Two tables sharing a primary/foreign key relationship:
  categories(category_id PK, category_name)
  books(book_id PK, ..., category_id FK -> categories.category_id)
"""
import sqlite3

SCHEMA = """
CREATE TABLE categories (
    category_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT UNIQUE NOT NULL
);

CREATE TABLE books (
    book_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title             TEXT NOT NULL,
    price_gbp         REAL NOT NULL,
    price_inr         REAL NOT NULL,
    rating            INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    in_stock          INTEGER NOT NULL CHECK (in_stock IN (0, 1)),
    availability_raw  TEXT,
    category_id       INTEGER NOT NULL REFERENCES categories(category_id)
);
"""


def create_schema(conn):
    conn.executescript("DROP TABLE IF EXISTS books; DROP TABLE IF EXISTS categories;")
    conn.executescript(SCHEMA)
    conn.commit()


def load_data(conn, clean_df):
    """Insert cleaned book rows into the normalized schema: categories first,
    then books linked to them via category_id (FK)."""
    categories = sorted(clean_df["category"].unique())
    conn.executemany(
        "INSERT INTO categories (category_name) VALUES (?)",
        [(c,) for c in categories],
    )
    conn.commit()

    category_ids = dict(conn.execute("SELECT category_name, category_id FROM categories").fetchall())

    rows = [
        (
            row.title,
            row.price_gbp,
            row.price_inr,
            row.rating,
            int(row.in_stock),
            row.availability_raw,
            category_ids[row.category],
        )
        for row in clean_df.itertuples(index=False)
    ]
    conn.executemany(
        """INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, availability_raw, category_id)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def build_database(clean_df, db_path):
    conn = sqlite3.connect(db_path)
    create_schema(conn)
    load_data(conn, clean_df)
    return conn
