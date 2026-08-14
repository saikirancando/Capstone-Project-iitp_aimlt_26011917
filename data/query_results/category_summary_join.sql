SELECT
            c.category_name AS category_name,
            COUNT(*) AS n_books,
            ROUND(AVG(b.price_gbp), 2) AS avg_price_gbp,
            ROUND(AVG(b.rating), 2) AS avg_rating
        FROM books b
        JOIN categories c ON b.category_id = c.category_id
        GROUP BY c.category_name
        ORDER BY n_books DESC, category_name ASC;
