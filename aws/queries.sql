-- Dataset size and duplicates
SELECT COUNT(*) AS rows_total,
       COUNT(DISTINCT track_id) AS unique_track_ids,
       COUNT(DISTINCT artists || '|' || track_name) AS unique_songs
FROM spotify.tracks;

-- Most and least popular genres (mean popularity, share at or above the 49-point "popular" threshold)
WITH g AS (
  SELECT track_genre,
         COUNT(*) AS songs,
         ROUND(AVG(CAST(popularity AS double)), 1) AS mean_popularity,
         ROUND(AVG(CASE WHEN CAST(popularity AS integer) >= 49 THEN 1.0 ELSE 0.0 END), 3) AS share_popular
  FROM spotify.tracks
  GROUP BY track_genre
)
SELECT * FROM (SELECT * FROM g ORDER BY mean_popularity DESC LIMIT 5)
UNION ALL
SELECT * FROM (SELECT * FROM g ORDER BY mean_popularity ASC LIMIT 5)
ORDER BY mean_popularity DESC;

-- Explicit vs non-explicit songs
SELECT explicit,
       COUNT(*) AS songs,
       ROUND(AVG(CAST(popularity AS double)), 1) AS mean_popularity,
       ROUND(AVG(CASE WHEN CAST(popularity AS integer) >= 49 THEN 1.0 ELSE 0.0 END), 3) AS share_popular
FROM spotify.tracks
GROUP BY explicit
ORDER BY explicit;

-- Artists with the most songs at or above the popular threshold (at least 20 songs in the data)
SELECT split_part(artists, ';', 1) AS first_artist,
       COUNT(*) AS songs,
       SUM(CASE WHEN CAST(popularity AS integer) >= 49 THEN 1 ELSE 0 END) AS popular_songs,
       ROUND(AVG(CAST(popularity AS double)), 1) AS mean_popularity
FROM spotify.tracks
GROUP BY split_part(artists, ';', 1)
HAVING COUNT(*) >= 20
ORDER BY popular_songs DESC
LIMIT 10
