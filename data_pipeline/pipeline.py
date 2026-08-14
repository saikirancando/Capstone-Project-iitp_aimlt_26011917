"""Scrape book listings from books.toscrape.com across multiple categories.

Captures, per book: title, price (raw text), star_rating (raw text),
availability (raw text) and category. Cleaning/type-conversion happens
downstream in clean.py.
"""
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://books.toscrape.com/catalogue/category/books"
CATEGORIES = {
    "Fiction":        f"{BASE}/fiction_10/index.html",
    "Mystery":        f"{BASE}/mystery_3/index.html",
    "Sequential Art": f"{BASE}/sequential-art_5/index.html",
}

HEADERS = {"User-Agent": "Module3-SaiProject-Scraper/1.0 (educational use)"}
REQUEST_DELAY = 0.3  # be polite to the sandbox site between page requests


def fetch_soup(url):
    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()
    # The server doesn't send a charset in Content-Type, so requests defaults
    # to ISO-8859-1 per HTTP spec; the page is actually UTF-8 (mangles "£" otherwise).
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def parse_book(article, category_name):
    """Pull the raw (uncleaned) fields for one <article class="product_pod"> block."""
    title = article.h3.a["title"]
    price_text = article.select_one("p.price_color").get_text(strip=True)
    star_classes = article.select_one("p.star-rating")["class"]
    star_rating = next((c for c in star_classes if c != "star-rating"), "")
    availability = article.select_one("p.instock.availability").get_text(strip=True)
    return {
        "title": title,
        "price": price_text,
        "star_rating": star_rating,
        "availability": availability,
        "category": category_name,
    }


def scrape_category(url, category_name, books):
    """Fetch every paginated listing page for one category, appending parsed
    book dicts to the shared `books` list (in place, matching the original
    project skeleton's call signature)."""
    next_url = url
    while next_url:
        soup = fetch_soup(next_url)
        for article in soup.select("article.product_pod"):
            books.append(parse_book(article, category_name))

        next_link = soup.select_one("li.next a")
        next_url = urljoin(next_url, next_link["href"]) if next_link else None
        if next_url:
            time.sleep(REQUEST_DELAY)
    return books


def scrape_all(categories=None):
    """Scrape every configured category and return a flat list of book dicts."""
    categories = categories or CATEGORIES
    books = []
    for name, url in categories.items():
        scrape_category(url, name, books)
    return books


if __name__ == "__main__":
    books = scrape_all()
    print(len(books), "books scraped")
    print(books[0])
