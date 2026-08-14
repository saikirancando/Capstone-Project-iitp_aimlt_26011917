"""Clean and type-convert raw scraped book records.

Parsing failures are handled differently depending on the field, and the
choice is deliberate:

  - price_gbp / rating are numeric/ordinal fields that feed downstream
    aggregates (averages, sorts, price bands). A handful of unparsable
    values are median-imputed rather than dropped, so a few messy rows
    don't shrink the dataset, and the median is a robust stand-in that
    won't skew those aggregates the way a mean would.
  - in_stock is a boolean, business-critical field (a stock status).
    There's no sensible "median" of a boolean, and guessing True/False
    for a row we can't confidently classify could mislead anyone using
    the data to reason about inventory. Rows with unparsable availability
    text are dropped instead.
  - title is required for a row to be meaningful at all; rows with a
    missing/empty title are dropped.
"""
import pandas as pd

RATING_WORDS = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
GBP_TO_INR = 105.50  # fixed, project-defined baseline rate (not live/market)


def _parse_price(text):
    if not isinstance(text, str):
        return None
    cleaned = text.strip().lstrip("£").replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_rating(word):
    return RATING_WORDS.get(str(word).strip(), None)


def _parse_in_stock(text):
    if not isinstance(text, str):
        return None
    normalized = text.strip().lower()
    if "out of stock" in normalized:
        return False
    if "in stock" in normalized:
        return True
    return None  # unrecognized text - can't confidently classify


def clean_books(raw_books):
    """raw_books: list of dicts as produced by pipeline.scrape_all()
    (keys: title, price, star_rating, availability, category).

    Returns (clean_df, report): clean_df has one row per surviving book with
    columns [title, category, price_gbp, price_inr, rating, in_stock,
    availability_raw]; report is a dict summarizing rows dropped/imputed.
    """
    df = pd.DataFrame(raw_books)
    report = {"input_rows": len(df)}

    before = len(df)
    df = df[df["title"].notna() & (df["title"].str.strip() != "")]
    report["dropped_missing_title"] = before - len(df)

    df["price_gbp"] = df["price"].apply(_parse_price)
    df["rating"] = df["star_rating"].apply(_parse_rating)
    df["in_stock"] = df["availability"].apply(_parse_in_stock)

    report["imputed_price"] = int(df["price_gbp"].isna().sum())
    if report["imputed_price"]:
        df["price_gbp"] = df["price_gbp"].fillna(df["price_gbp"].median())

    report["imputed_rating"] = int(df["rating"].isna().sum())
    if report["imputed_rating"]:
        df["rating"] = df["rating"].fillna(round(df["rating"].median()))
    df["rating"] = df["rating"].astype(int)

    before = len(df)
    report["dropped_unparsable_availability"] = int(df["in_stock"].isna().sum())
    df = df[df["in_stock"].notna()]
    df["in_stock"] = df["in_stock"].astype(bool)
    report["dropped_total"] = report["dropped_missing_title"] + report["dropped_unparsable_availability"]

    df["price_inr"] = (df["price_gbp"] * GBP_TO_INR).round(2)

    df = df.rename(columns={"availability": "availability_raw"})
    df = df[["title", "category", "price_gbp", "price_inr", "rating", "in_stock", "availability_raw"]]
    df = df.reset_index(drop=True)

    report["output_rows"] = len(df)
    return df, report


def _demo_messy_data():
    """Prove the cleaner survives messy rows without crashing, since the
    live site rarely (if ever) serves malformed fields. Run directly with
    `python -m data_pipeline.clean`."""
    messy_books = [
        {"title": "Clean Book", "price": "£12.50", "star_rating": "Four", "availability": "In stock (3 available)", "category": "Test"},
        {"title": "Bad Price", "price": "N/A", "star_rating": "Three", "availability": "In stock", "category": "Test"},
        {"title": "Bad Rating", "price": "£9.99", "star_rating": "Zero", "availability": "In stock", "category": "Test"},
        {"title": "Bad Availability", "price": "£20.00", "star_rating": "Five", "availability": "Unknown", "category": "Test"},
        {"title": "", "price": "£5.00", "star_rating": "One", "availability": "In stock", "category": "Test"},
        {"title": "Another Clean Book", "price": "£30.00", "star_rating": "Two", "availability": "Out of stock", "category": "Test"},
    ]
    df, report = clean_books(messy_books)
    print("Report:", report)
    print(df)


if __name__ == "__main__":
    _demo_messy_data()
