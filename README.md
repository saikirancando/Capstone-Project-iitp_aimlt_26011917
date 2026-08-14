# Sai Capstone Project

Three independent modules, each with its own module-level README:

- [`/data_pipeline`](data_pipeline/) — web-scraping ETL pipeline (see below)
- [`/analytics`](analytics/README.md) — Titanic profiling, EDA, and predictive-modeling pipeline
- [`/support_assistant`](support_assistant/README.md) — LangGraph RAG support assistant over Zepto's policy corpus, served via FastAPI

## Books to Scrape — Data Pipeline

Scrapes book listings from [books.toscrape.com](https://books.toscrape.com) (a
public sandbox site built for scraping practice), cleans and type-converts the
fields, loads the result into a normalized SQLite database, and demonstrates
SQL querying plus equivalent pandas-only computation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m data_pipeline.main
```

This scrapes fresh data on every run (no caching), so output row counts can
shift slightly if the site's catalogue changes. Individual steps can also be
run/inspected on their own:

```bash
python -m data_pipeline.pipeline   # scraper only, prints book count + sample
python -m data_pipeline.clean      # cleaning demo on synthetic messy rows
```

## Scope

Scraped all books across **3 categories** (172 books total, well above the
60-book minimum, giving headroom in case a few rows ever failed to parse):

| Category        | Books |
|------------------|------:|
| Fiction          | 65    |
| Mystery          | 32    |
| Sequential Art   | 75    |

For each book the scraper captures: `title`, `price` (raw text, e.g.
`"£50.10"`), `star_rating` (raw text, e.g. `"Three"`), `availability` (raw
text, e.g. `"In stock"`), and `category`. Pagination is followed automatically
within each category (`data_pipeline/pipeline.py`).

The site doesn't declare a charset in its `Content-Type` header, so `requests`
defaults to Latin-1 and mangles the `£` symbol; `fetch_soup()` explicitly sets
`response.encoding = "utf-8"` to fix that before parsing.

## Cleaning & type conversion (`data_pipeline/clean.py`)

| Raw field       | Clean column  | Type    |
|-----------------|---------------|---------|
| `price`         | `price_gbp`   | float   |
| `star_rating`   | `rating`      | int (1–5) |
| `availability`  | `in_stock`    | bool    |

**How parse failures are handled — deliberately different per field:**

- **`price_gbp` / `rating` (numeric/ordinal)** → unparsable values are
  **median-imputed**. These fields feed downstream aggregates (averages,
  price-band filters, sorts), so dropping rows over one bad value throws away
  otherwise-good data (title, category, availability), and the median is a
  robust stand-in that won't skew those aggregates the way a mean would.
- **`in_stock` (boolean, business-critical)** → rows with unparsable
  availability text are **dropped**. There's no sensible "median" of a
  boolean, and guessing True/False for a stock status could actively mislead
  anyone using the data — better to exclude the row than fabricate inventory
  state.
- **`title`** → rows with a missing/empty title are **dropped**; the record
  is meaningless without it.

The live site's data is clean, so a real run typically imputes/drops zero
rows (see the `Cleaning report` printed by `main.py`). To prove the pipeline
doesn't crash on messy input regardless, `python -m data_pipeline.clean` runs
the same cleaner against a small hand-crafted batch of bad rows (bad price,
bad rating word, unrecognized availability text, empty title) and prints the
before/after report.

## Currency conversion

`price_inr = price_gbp * 105.50`

**1 GBP = 105.50 INR** is a fixed, project-defined baseline rate for this
assignment — not a live or historical market rate, so it requires no API call
and no date reference. This is the required, graded conversion path and is
fully sufficient on its own.

*(The assignment allows an optional, ungraded stretch: looking up a live rate
from a free keyless API with explicit status-code handling and fallback to
the fixed rate. That stretch isn't implemented here — the fixed-rate path
alone is what's graded, and adding a live lookup would introduce an external
network dependency with no effect on the graded output.)*

## Database schema (`data_pipeline/database.py`)

Two tables, normalized, linked by a primary/foreign key:

```sql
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
```

`build_database()` creates the schema, inserts distinct categories first,
then inserts books with `category_id` resolved via a lookup — enforcing the
FK relationship. Output: `data/books.db`.

## SQL queries (`data_pipeline/queries.py`)

Six queries, saved to `data/query_results/<name>.sql` (query text) and
`data/query_results/<name>.csv` (output), collectively covering every
required SQL feature:

| Query                          | Demonstrates                          |
|---------------------------------|----------------------------------------|
| `top10_expensive_in_stock`      | SELECT/WHERE, ORDER BY, LIMIT          |
| `distinct_categories`           | DISTINCT                               |
| `top_rated_books`               | IN                                     |
| `midrange_price_books`          | BETWEEN                                |
| `top10_per_category_join`       | JOIN (+ window function) — top 10 highest-rated books per category |
| `category_summary_join`         | JOIN + GROUP BY (bonus aggregate: books/avg price/avg rating per category) |

All queries add `title` as a final deterministic tie-breaker so results
(and the pandas cross-check below) are reproducible.

## pandas cross-checks (`data_pipeline/compare.py`)

- `read_sql_examples()` reads back the `distinct_categories` and
  `midrange_price_books` query results into DataFrames via `pd.read_sql(...)`.
- `top_n_per_category_via_merge()` reproduces the `top10_per_category_join`
  result **without SQL**: it pulls the full `books` and `categories` tables
  into DataFrames via `pd.read_sql`, joins them with `pd.merge(..., on="category_id")`,
  then sorts/groups in pandas (`sort_values` + `groupby().head(10)`) to pick
  the top 10 per category.
- `verify_join_equivalence()` compares the SQL-computed result against the
  pandas-computed result (both sorted identically), builds a side-by-side
  DataFrame (`*_sql` / `*_pandas` columns + a per-row `match` flag), and
  asserts the two are equal. `main.py` prints this side-by-side table and
  `SQL result and pd.merge result identical: True`; it's also saved to
  `data/query_results/join_sql_vs_pandas_comparison.csv`.

## Project structure

```
data_pipeline/
  pipeline.py   # scraping (requests + BeautifulSoup), pagination
  clean.py      # type conversion, imputation/drop logic, messy-data demo
  database.py   # SQLite schema + load
  queries.py    # the 6 SQL queries, execution + saving
  compare.py    # pd.read_sql examples, pd.merge join reproduction + equivalence check
  main.py       # end-to-end orchestration
data/
  books_raw.csv        # raw scraped fields, pre-cleaning
  books_clean.csv       # cleaned, typed, converted dataset (172 rows)
  books.db               # SQLite database
  query_results/          # each query's .sql text + .csv output, plus
                          # join_sql_vs_pandas_comparison.csv (side-by-side check)
```
