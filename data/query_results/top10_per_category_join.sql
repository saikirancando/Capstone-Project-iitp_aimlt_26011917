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
