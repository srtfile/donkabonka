"""
filmography_db.py — Fast SQLite bridge linking face_index.npz `tmdb_id` to `entertainment.db`
(from https://github.com/srtfile/multimediadetectionbuilder).

Returns a matched person's:
  - Birth date, death year, and computed current age (`person_info`)
  - Full contribution counts (movies, TV shows, other titles, total credits)
  - Latest-year-first categorized filmography lists (movies, tv_shows, other) with:
      poster_url, role/category, character name, year, episodes, IMDb rating,
      clickable IMDb/TMDB links, Official YouTube Trailer link, and Official YouTube link.
"""

from __future__ import annotations

from datetime import date
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any
from urllib.parse import quote_plus

log = logging.getLogger("entface.filmography")

DEFAULT_DB_RELEASE_URL = (
    "https://github.com/srtfile/multimediadetectionbuilder/releases/download/latest-db/entertainment.db.gz"
)


def compute_age_info(
    birthday: str | None = None,
    birth_year: int | None = None,
    death_year: int | None = None,
) -> dict[str, Any]:
    """Computes current age (or age at death) and a clean display string from DOB / birth_year."""
    b_str = str(birthday or "").strip()
    by: int | None = int(birth_year) if birth_year else None
    dy: int | None = int(death_year) if death_year else None
    age: int | None = None

    today = date.today()
    parsed_date: date | None = None
    if len(b_str) >= 10 and b_str[4] == "-" and b_str[7] == "-":
        try:
            y, m, d = int(b_str[:4]), int(b_str[5:7]), int(b_str[8:10])
            parsed_date = date(y, m, d)
            by = y
        except ValueError:
            parsed_date = None
    elif len(b_str) >= 4 and b_str[:4].isdigit() and by is None:
        by = int(b_str[:4])

    if dy and by and dy >= by:
        age = dy - by
    elif parsed_date is not None:
        age = today.year - parsed_date.year - (
            (today.month, today.day) < (parsed_date.month, parsed_date.day)
        )
    elif by is not None and 1800 <= by <= today.year:
        age = today.year - by

    display = ""
    if b_str or by:
        dob_part = b_str if b_str else str(by)
        if dy:
            display = f"Born: {dob_part} • Died {dy}" + (f" (Age {age})" if age is not None else "")
        elif age is not None:
            display = f"Born: {dob_part} • Age {age}"
        else:
            display = f"Born: {dob_part}"

    return {
        "birthday": b_str,
        "birth_year": by,
        "death_year": dy,
        "age": age,
        "deceased": bool(dy),
        "display": display,
    }


def make_youtube_links(title: str, year: int | str | None = None, media_hint: str = "") -> tuple[str, str]:
    """Builds clean Official YouTube Trailer and Official YouTube search URLs for any title."""
    base = f"{title} {year}".strip() if year else title.strip()
    q_trailer = quote_plus(f"{base} {media_hint} official trailer".strip())
    q_official = quote_plus(f"{base} {media_hint} official".strip())
    return (
        f"https://www.youtube.com/results?search_query={q_trailer}",
        f"https://www.youtube.com/results?search_query={q_official}",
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
        max_movies: int = 40,
        max_tv: int = 35,
        max_other: int = 20,
    ) -> dict[str, Any] | None:
        conn = self._conn()
        if conn is None:
            return None
        try:
            prow = conn.execute(
                "SELECT birthday, birth_year, death_year FROM persons WHERE tmdb_person_id = ?",
                (int(tmdb_person_id),),
            ).fetchone()
            person_info = compute_age_info(
                birthday=prow["birthday"] if prow else None,
                birth_year=prow["birth_year"] if prow else None,
                death_year=prow["death_year"] if prow else None,
            )

            st = conn.execute(
                "SELECT * FROM person_stats WHERE tmdb_person_id = ?",
                (int(tmdb_person_id),),
            ).fetchone()

            rows = conn.execute(
                """
                SELECT
                    c.category, c.characters, c.episode_count,
                    t.title_type, t.primary_title, t.start_year, t.end_year,
                    t.imdb_rating, t.imdb_votes, t.imdb_url, t.tmdb_url, t.poster_url
                FROM credits c
                JOIN titles t ON t.title_key = c.title_key
                WHERE c.tmdb_person_id = ?
                ORDER BY COALESCE(t.start_year, 0) DESC, COALESCE(t.imdb_votes, 0) DESC
                LIMIT 350
                """,
                (int(tmdb_person_id),),
            ).fetchall()

            movies: list[dict[str, Any]] = []
            tv_shows: list[dict[str, Any]] = []
            other: list[dict[str, Any]] = []

            for r in rows:
                tt = r["title_type"] or ""
                title = r["primary_title"] or "Unknown"
                yr = r["start_year"]
                hint = "movie" if tt in ("movie", "tvMovie") else ("tv series" if tt in ("tvSeries", "tvMiniSeries") else "")
                yt_trailer, yt_official = make_youtube_links(title, yr, hint)
                item = {
                    "title": title,
                    "year": yr,
                    "end_year": r["end_year"],
                    "title_type": tt,
                    "role": r["category"] or "cast",
                    "character": r["characters"] or "",
                    "episodes": r["episode_count"] or 0,
                    "imdb_rating": r["imdb_rating"],
                    "poster_url": r["poster_url"] or "",
                    "imdb_url": r["imdb_url"] or "",
                    "tmdb_url": r["tmdb_url"] or "",
                    "youtube_trailer_url": yt_trailer,
                    "youtube_official_url": yt_official,
                }
                if tt in ("movie", "tvMovie"):
                    if len(movies) < max_movies:
                        movies.append(item)
                elif tt in ("tvSeries", "tvMiniSeries"):
                    if len(tv_shows) < max_tv:
                        tv_shows.append(item)
                else:
                    if len(other) < max_other:
                        other.append(item)

            # Guarantee latest-year-first ordering inside each bucket
            movies.sort(key=lambda x: (int(x.get("year") or 0), float(x.get("imdb_rating") or 0.0)), reverse=True)
            tv_shows.sort(key=lambda x: (int(x.get("year") or 0), float(x.get("imdb_rating") or 0.0)), reverse=True)
            other.sort(key=lambda x: (int(x.get("year") or 0), float(x.get("imdb_rating") or 0.0)), reverse=True)

            summary = {
                "acting_movies": int(st["acting_movie_count"]) if st else sum(1 for m in movies if "act" in m["role"].lower()),
                "acting_tv_shows": int(st["acting_tv_show_count"]) if st else sum(1 for t in tv_shows if "act" in t["role"].lower()),
                "total_movies": int(st["movie_count"]) if st else len(movies),
                "total_tv_shows": int(st["tv_show_count"]) if st else len(tv_shows),
                "other_titles": int(st["other_count"]) if st else len(other),
                "total_movies_and_tv": int(st["total_movies_and_tv"]) if st else (len(movies) + len(tv_shows)),
                "total_all_credits": int(st["total_all_credits"]) if st else (len(movies) + len(tv_shows) + len(other)),
            }

            if summary["total_all_credits"] == 0 and not movies and not tv_shows and not other and not person_info["display"]:
                return None

            return {
                "person_info": person_info,
                "summary": summary,
                "movies": movies,
                "tv_shows": tv_shows,
                "other": other,
            }
        except sqlite3.Error as exc:
            log.warning("Filmography lookup error for tmdb_id=%s: %s", tmdb_person_id, exc)
            return None
