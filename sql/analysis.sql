-- WANDS relevance-label analysis (SQLite dialect; also runs on PostgreSQL with minor edits).
-- Tables: products(product_id, product_name, product_class, category, rating_count,
--                  average_rating, review_count)
--         queries(query_id, query, query_class)
--         labels(query_id, product_id, label, gain)      -- label in Exact/Partial/Irrelevant
-- Each block starts with "-- name: <id>" and is run by sql_analysis.py.

-- name: label_distribution
SELECT label,
       COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM labels), 1) AS pct
FROM labels
GROUP BY label
ORDER BY n DESC;

-- name: judgments_per_query
SELECT COUNT(*)            AS n_queries,
       MIN(c)              AS min_judged,
       ROUND(AVG(c), 1)    AS avg_judged,
       MAX(c)              AS max_judged
FROM (SELECT query_id, COUNT(*) AS c FROM labels GROUP BY query_id);

-- name: per_query_label_coverage
-- Almost every product is judged for SOME query, but for any single query only a
-- small slice of the catalogue was judged. Unjudged products are treated as
-- Irrelevant in the main evaluation, so this is the number that bounds how
-- trustworthy that assumption is (hence the "judged only" robustness table).
SELECT (SELECT COUNT(*) FROM products) AS n_products,
       ROUND(AVG(c), 1) AS avg_judged_per_query,
       ROUND(100.0 * AVG(c) / (SELECT COUNT(*) FROM products), 2) AS pct_of_catalog_judged_per_query
FROM (SELECT query_id, COUNT(*) AS c FROM labels GROUP BY query_id);

-- name: queries_without_exact
-- Queries with no Exact match at all (often brand / product-name lookups the
-- catalogue cannot satisfy). They are excluded from evaluation: no ideal ranking exists.
SELECT COUNT(*) AS n_queries_zero_exact
FROM (SELECT query_id FROM labels GROUP BY query_id HAVING SUM(label = 'Exact') = 0);

-- name: hardest_queries
-- Queries with the smallest (non-zero) share of Exact matches, >=100 judgments:
-- needle-in-a-haystack queries where a ranker has little to surface.
SELECT q.query,
       COUNT(*) AS judged,
       SUM(l.label = 'Exact') AS n_exact,
       ROUND(100.0 * SUM(l.label = 'Exact') / COUNT(*), 1) AS exact_pct
FROM labels l
JOIN queries q ON q.query_id = l.query_id
GROUP BY l.query_id, q.query
HAVING COUNT(*) >= 100 AND SUM(l.label = 'Exact') > 0
ORDER BY exact_pct ASC, judged DESC
LIMIT 15;

-- name: most_ambiguous_queries
-- Highest share of Partial labels = queries whose intent annotators found vague.
SELECT q.query,
       COUNT(*) AS judged,
       ROUND(100.0 * SUM(l.label = 'Partial') / COUNT(*), 1) AS partial_pct,
       ROUND(100.0 * SUM(l.label = 'Exact') / COUNT(*), 1)   AS exact_pct
FROM labels l
JOIN queries q ON q.query_id = l.query_id
GROUP BY l.query_id, q.query
HAVING COUNT(*) >= 100
ORDER BY partial_pct DESC
LIMIT 15;

-- name: product_class_exact_rate
-- Which product classes are rarely an Exact match (>=300 judgments)?
SELECT p.product_class,
       COUNT(*) AS judged,
       ROUND(100.0 * AVG(l.label = 'Exact'), 1) AS exact_pct,
       ROUND(100.0 * AVG(l.label = 'Irrelevant'), 1) AS irrelevant_pct
FROM labels l
JOIN products p ON p.product_id = l.product_id
WHERE p.product_class <> ''
GROUP BY p.product_class
HAVING COUNT(*) >= 300
ORDER BY exact_pct ASC
LIMIT 15;

-- name: popularity_bias
-- Do heavily-reviewed products get judged Exact more often? (sanity check on
-- whether rating_count is a legitimate ranking feature or a label shortcut)
SELECT CASE WHEN p.rating_count = 0   THEN '0'
            WHEN p.rating_count < 10  THEN '1-9'
            WHEN p.rating_count < 100 THEN '10-99'
            ELSE '100+' END AS rating_count_bucket,
       COUNT(*) AS judged,
       ROUND(100.0 * AVG(l.label = 'Exact'), 1)      AS exact_pct,
       ROUND(100.0 * AVG(l.label = 'Irrelevant'), 1) AS irrelevant_pct
FROM labels l
JOIN products p ON p.product_id = l.product_id
GROUP BY rating_count_bucket
ORDER BY MIN(p.rating_count);

-- name: top_queries_per_query_class
-- Window function: within each query class, the 3 queries with the most Exact matches.
WITH q_stats AS (
    SELECT query_id, SUM(label = 'Exact') AS n_exact
    FROM labels
    GROUP BY query_id
), ranked AS (
    SELECT q.query_class, q.query, s.n_exact,
           ROW_NUMBER() OVER (PARTITION BY q.query_class ORDER BY s.n_exact DESC, q.query) AS rn
    FROM q_stats s
    JOIN queries q ON q.query_id = s.query_id
    WHERE q.query_class <> ''
)
SELECT query_class, query, n_exact
FROM ranked
WHERE rn <= 3
ORDER BY query_class, rn
LIMIT 40;
