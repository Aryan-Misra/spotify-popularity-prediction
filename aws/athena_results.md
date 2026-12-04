# Athena SQL results

Run against `spotify.tracks` (raw CSV in S3) on 2026-12-04.

## Dataset size and duplicates

```sql
SELECT COUNT(*) AS rows_total,
       COUNT(DISTINCT track_id) AS unique_track_ids,
       COUNT(DISTINCT artists || '|' || track_name) AS unique_songs
FROM spotify.tracks
```

| rows_total | unique_track_ids | unique_songs |
|---|---|---|
| 114000 | 89741 | 81344 |

## Most and least popular genres (mean popularity, share at or above the 49-point "popular" threshold)

```sql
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
ORDER BY mean_popularity DESC
```

| track_genre | songs | mean_popularity | share_popular |
|---|---|---|---|
| pop-film | 1000 | 59.3 | 0.944 |
| k-pop | 1000 | 56.9 | 0.74 |
| chill | 1000 | 53.7 | 0.801 |
| sad | 1000 | 52.4 | 0.737 |
| grunge | 1000 | 49.6 | 0.658 |
| chicago-house | 1000 | 12.3 | 0.01 |
| detroit-techno | 1000 | 11.2 | 0.005 |
| latin | 1000 | 8.3 | 0.108 |
| romance | 1000 | 3.2 | 0.0 |
| iranian | 1000 | 2.2 | 0.0 |

## Explicit vs non-explicit songs

```sql
SELECT explicit,
       COUNT(*) AS songs,
       ROUND(AVG(CAST(popularity AS double)), 1) AS mean_popularity,
       ROUND(AVG(CASE WHEN CAST(popularity AS integer) >= 49 THEN 1.0 ELSE 0.0 END), 3) AS share_popular
FROM spotify.tracks
GROUP BY explicit
ORDER BY explicit
```

| explicit | songs | mean_popularity | share_popular |
|---|---|---|---|
| False | 104253 | 32.9 | 0.264 |
| True | 9747 | 36.5 | 0.352 |

## Artists with the most songs at or above the popular threshold (at least 20 songs in the data)

```sql
SELECT split_part(artists, ';', 1) AS first_artist,
       COUNT(*) AS songs,
       SUM(CASE WHEN CAST(popularity AS integer) >= 49 THEN 1 ELSE 0 END) AS popular_songs,
       ROUND(AVG(CAST(popularity AS double)), 1) AS mean_popularity
FROM spotify.tracks
GROUP BY split_part(artists, ';', 1)
HAVING COUNT(*) >= 20
ORDER BY popular_songs DESC
LIMIT 10
```

| first_artist | songs | popular_songs | mean_popularity |
|---|---|---|---|
| The Beatles | 280 | 276 | 61.0 |
| Pritam | 302 | 201 | 53.1 |
| Linkin Park | 252 | 173 | 55.6 |
| BTS | 164 | 164 | 68.6 |
| Elvis Presley | 175 | 153 | 55.0 |
| Yuvan Shankar Raja | 226 | 139 | 52.5 |
| ILLENIUM | 258 | 128 | 40.5 |
| Arctic Monkeys | 152 | 123 | 55.7 |
| Marshmello | 178 | 103 | 44.1 |
| XXXTENTACION | 108 | 99 | 62.6 |
