"""
filmography_db.py — Fast SQLite bridge linking face_index.npz `tmdb_id` to `entertainment.db`
(from https://github.com/srtfile/multimediadetectionbuilder).

Returns a matched person's full contribution counts (movies, TV shows, other titles, total credits)
and categorized filmography lists (movies, tv_shows, other) with role/category (actor, director,
writer, producer, etc.), character name, year, IMDb rating, and clickable IMDb/TMDB links.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any

log = logging.getLogger("entface.filmography")

DEFAULT_DB_RELEASE_URL = (
    "https://github.com/srtfile/multimediadetectionbuilder/releases/download/latest-db/entertainment.db.gz"
)


class FilmographyDB:
    """Thread-safe read-only wrapper around `data/entertainment.db`."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._tls = threading.local()
        self.available = self.db_path.exists() and self.db_path.stat().st_size > 0
        if self.available:
            log.info("Linked filmography database: %s (%.1f MB)", self.db_path.name, self.db_path.stat().st_size / 1048576)

    def _conn(self) -> sqlite3.Connection | None:
        if not self.available:
            return None
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._tls.conn = conn
        return conn

    def get_person_filmography(
        self,
        tmdb_person_id: int,
        max_movies: int = 30,
        max_tv: int = 25,
        max_other: int = 15,
    ) -> dict[str, Any] | None:
        conn = self._conn()
        if conn is None:
            return None
        try:
            st = conn.execute(
                "SELECT * FROM person_stats WHERE tmdb_person_id = ?",
                (int(tmdb_person_id),),
            ).fetchone()

            rows = conn.execute(
                """
                SELECT
                    c.category, c.characters, c.episode_count,
                    t.title_type, t.primary_title, t.start_year, t.end_year,
                    t.imdb_rating, t.imdb_votes, t.imdb_url, t.tmdb_url
                FROM credits c
                JOIN titles t ON t.title_key = c.title_key
                WHERE c.tmdb_person_id = ?
                ORDER BY COALESCE(t.imdb_votes, 0) DESC, COALESCE(t.start_year, 0) DESC
                LIMIT 250
                """,
                (int(tmdb_person_id),),
            ).fetchall()

            movies: list[dict[str, Any]] = []
            tv_shows: list[dict[str, Any]] = []
            other: list[dict[str, Any]] = []

            for r in rows:
                item = {
                    "title": r["primary_title"] or "Unknown",
                    "year": r["start_year"],
                    "end_year": r["end_year"],
                    "title_type": r["title_type"] or "",
                    "role": r["category"] or "cast",
                    "character": r["characters"] or "",
                    "episodes": r["episode_count"] or 0,
                    "imdb_rating": r["imdb_rating"],
                    "imdb_url": r["imdb_url"] or "",
                    "tmdb_url": r["tmdb_url"] or "",
                }
                tt = r["title_type"]
                if tt in ("movie", "tvMovie"):
                    if len(movies) < max_movies:
                        movies.append(item)
                elif tt in ("tvSeries", "tvMiniSeries"):
                    if len(tv_shows) < max_tv:
                        tv_shows.append(item)
                else:
                    if len(other) < max_other:
                        other.append(item)

            summary = {
                "acting_movies": int(st["acting_movie_count"]) if st else sum(1 for m in movies if "act" in m["role"].lower()),
                "acting_tv_shows": int(st["acting_tv_show_count"]) if st else sum(1 for t in tv_shows if "act" in t["role"].lower()),
                "total_movies": int(st["movie_count"]) if st else len(movies),
                "total_tv_shows": int(st["tv_show_count"]) if st else len(tv_shows),
                "other_titles": int(st["other_count"]) if st else len(other),
                "total_movies_and_tv": int(st["total_movies_and_tv"]) if st else (len(movies) + len(tv_shows)),
                "total_all_credits": int(st["total_all_credits"]) if st else (len(movies) + len(tv_shows) + len(other)),
            }

            if summary["total_all_credits"] == 0 and not movies and not tv_shows and not other:
                return None

            return {
                "summary": summary,
                "movies": movies,
                "tv_shows": tv_shows,
                "other": other,
            }
        except sqlite3.Error as exc:
            log.warning("Filmography lookup error for tmdb_id=%s: %s", tmdb_person_id, exc)
            return None
