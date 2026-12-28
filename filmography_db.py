"""
filmography_db.py — Fast SQLite bridge linking face_index.npz `tmdb_id` to `entertainment.db`
(from https://github.com/srtfile/multimediadetectionbuilder).

Returns a matched person's:
  - Birth date, death year, and computed current age (`person_info`)
  - Full contribution counts (movies, TV shows, other titles, total credits)
  - Latest-year-first categorized filmography lists (movies, tv_shows, other) with:
      poster_url, role/category, character name, year, episodes, IMDb rating,
      clickable IMDb/TMDB links, and DIRECT `https://www.youtube.com/watch?v=...`
      Official Trailer & Official YouTube video links (resolved in parallel via TMDB API
      with YouTube direct videoId fallback and local JSON cache).
"""

from __future__ import annotations

import concurrent.futures
from datetime import date
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any
from urllib.parse import quote_plus

import requests

log = logging.getLogger("entface.filmography")

DEFAULT_DB_RELEASE_URL = (
    "https://github.com/srtfile/multimediadetectionbuilder/releases/download/latest-db/entertainment.db.gz"
)
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "2511af6b6a5c81cd5d6998c708120f71")
_YT_VIDEO_ID_RE = re.compile(r'"videoId":"([a-zA-Z0-9_-]{11})"')
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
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
    """Fallback helper (returns empty strings unless direct watch?v= URLs are resolved)."""
    return ("", "")


def _resolve_direct_youtube_for_item(
    title: str,
    year: int | str | None,
    tmdb_id: int | None,
    media_type: str,
    title_type: str,
) -> tuple[str, str, str]:
    """
    Resolves DIRECT `https://www.youtube.com/watch?v=...` links AND exact `release_date` (`YYYY-MM-DD`):
      1. Official Trailer (`youtube_trailer_url`)
      2. Official YouTube Video (`youtube_official_url`)
      3. Exact TMDB `release_date` / `first_air_date` (`exact_date`)
    Uses TMDB `/{movie|tv}/{id}?append_to_response=videos` (single request), then falls back
    to extracting direct `watch?v=` video IDs from YouTube search HTML.
    """
    tr_url = ""
    off_url = ""
    exact_date = ""

    # 1. Official TMDB /{movie|tv}/{id}?append_to_response=videos (gets exact release_date + studio YouTube videos)
    if tmdb_id and TMDB_API_KEY:
        endpoint = "tv" if (media_type == "tv" or title_type in ("tvSeries", "tvMiniSeries")) else "movie"
        try:
            r = requests.get(
                f"https://api.themoviedb.org/3/{endpoint}/{int(tmdb_id)}",
                params={"api_key": TMDB_API_KEY, "language": "en-US", "append_to_response": "videos"},
                headers={"User-Agent": _UA},
                timeout=5,
            )
            if r.status_code == 200:
                data = r.json()
                exact_date = str(data.get("release_date") or data.get("first_air_date") or "").strip()
                vids = [
                    v for v in ((data.get("videos") or {}).get("results") or [])
                    if v.get("site") == "YouTube" and v.get("key")
                ]
                if vids:
                    trailers = sorted(
                        [v for v in vids if v.get("type") == "Trailer"],
                        key=lambda v: (not bool(v.get("official", False)),),
                    )
                    others = sorted(
                        [v for v in vids if v.get("type") in ("Teaser", "Clip", "Featurette", "Opening Credits", "Behind the Scenes")],
                        key=lambda v: (not bool(v.get("official", False)),),
                    )
                    if trailers:
                        tr_url = f"https://www.youtube.com/watch?v={trailers[0]['key']}"
                    else:
                        best_any = sorted(vids, key=lambda v: (not bool(v.get("official", False)),))
                        tr_url = f"https://www.youtube.com/watch?v={best_any[0]['key']}"

                    for cand in (others + trailers + vids):
                        u = f"https://www.youtube.com/watch?v={cand['key']}"
                        if u != tr_url:
                            off_url = u
                            break
                    if not off_url:
                        off_url = tr_url
        except Exception:
            pass

    # 2. Direct YouTube videoId fallback when TMDB has no videos for this title
    if not tr_url and title:
        try:
            hint = "movie" if title_type in ("movie", "tvMovie") else ("tv series" if title_type in ("tvSeries", "tvMiniSeries") else "")
            q = quote_plus(f"{title} {year or ''} {hint} official trailer".strip())
            r = requests.get(
                f"https://www.youtube.com/results?search_query={q}",
                headers={"User-Agent": _UA, "Accept-Language": "en-US,en;q=0.9"},
                timeout=5,
            )
            if r.status_code == 200:
                seen_ids: list[str] = []
                for m in _YT_VIDEO_ID_RE.finditer(r.text):
                    vid = m.group(1)
                    if vid not in seen_ids:
                        seen_ids.append(vid)
                        if len(seen_ids) >= 2:
                            break
                if seen_ids:
                    tr_url = f"https://www.youtube.com/watch?v={seen_ids[0]}"
                    off_url = f"https://www.youtube.com/watch?v={seen_ids[1]}" if len(seen_ids) > 1 else tr_url
        except Exception:
            pass

    return tr_url, off_url, exact_date


class FilmographyDB:
    """Thread-safe read-only wrapper around `data/entertainment.db` with cached direct YouTube resolution."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._tls = threading.local()
        self._yt_lock = threading.Lock()
        self._yt_cache_path = self.db_path.parent / "youtube_cache.json"
        self._yt_cache: dict[str, list[str]] = self._load_yt_cache()
        self._social_cache_path = self.db_path.parent / "social_cache.json"
        self._social_cache: dict[str, list[dict[str, str]]] = self._load_json_cache(self._social_cache_path)
        self.available = self.db_path.exists() and self.db_path.stat().st_size > 0
        if self.available:
            log.info("Linked filmography database: %s (%.1f MB)", self.db_path.name, self.db_path.stat().st_size / 1048576)

    @staticmethod
    def _load_json_cache(path: Path) -> dict[str, Any]:
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    @staticmethod
    def _save_json_cache(path: Path, data: dict[str, Any]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            pass

    def _load_yt_cache(self) -> dict[str, list[str]]:
        return self._load_json_cache(self._yt_cache_path)

    def _save_yt_cache(self) -> None:
        self._save_json_cache(self._yt_cache_path, self._yt_cache)

    def get_person_socials(self, tmdb_person_id: int, imdb_id: str | None = None) -> list[dict[str, str]]:
        """
        Fetches verified official Wikipedia + global social media profiles for actors from ANY country
        by combining TMDB `/person/{id}?append_to_response=external_ids` with Wikidata `Special:EntityData`.
        """
        key = f"v2:{int(tmdb_person_id)}"
        with self._yt_lock:
            cached = self._social_cache.get(key)
            if isinstance(cached, list):
                return cached

        found: dict[str, dict[str, str]] = {}

        def _add(platform: str, label: str, handle: str, url: str) -> None:
            if platform not in found and url:
                found[platform] = {"platform": platform, "label": label, "handle": handle, "url": url}

        wd_id = ""
        resolved_imdb = str(imdb_id or "").strip()

        # 1. TMDB external_ids + homepage
        if TMDB_API_KEY:
            try:
                r = requests.get(
                    f"https://api.themoviedb.org/3/person/{int(tmdb_person_id)}",
                    params={"api_key": TMDB_API_KEY, "append_to_response": "external_ids"},
                    headers={"User-Agent": _UA},
                    timeout=5,
                )
                if r.status_code == 200:
                    data = r.json()
                    ext = data.get("external_ids") or {}
                    wd_id = str(ext.get("wikidata_id") or "").strip()
                    if not resolved_imdb and ext.get("imdb_id"):
                        resolved_imdb = str(ext["imdb_id"]).strip()

                    ig = str(ext.get("instagram_id") or "").strip().lstrip("@")
                    if ig:
                        _add("instagram", "Instagram", f"@{ig}", f"https://www.instagram.com/{ig}/")

                    fb = str(ext.get("facebook_id") or "").strip().lstrip("/")
                    if fb:
                        _add("facebook", "Facebook", fb, f"https://www.facebook.com/{fb}")

                    yt = str(ext.get("youtube_id") or "").strip().lstrip("@")
                    if yt:
                        yt_url = f"https://www.youtube.com/channel/{yt}" if yt.startswith("UC") else f"https://www.youtube.com/@{yt}"
                        _add("youtube", "YouTube", f"@{yt}" if not yt.startswith("UC") else "Channel", yt_url)

                    tw = str(ext.get("twitter_id") or "").strip().lstrip("@")
                    if tw:
                        _add("twitter", "X / Twitter", f"@{tw}", f"https://x.com/{tw}")

                    tt = str(ext.get("tiktok_id") or "").strip().lstrip("@")
                    if tt:
                        _add("tiktok", "TikTok", f"@{tt}", f"https://www.tiktok.com/@{tt}")

                    hp = str(data.get("homepage") or "").strip()
                    if hp.startswith("http"):
                        _add("website", "Website", "Official Site", hp)
            except Exception:
                pass

        # 2. If TMDB lacked wikidata_id, resolve Wikidata Q-ID via IMDb ID (P345)
        wd_headers = {"User-Agent": "donkabonka/1.0 (https://github.com/srtfile/donkabonka)"}
        if not wd_id and resolved_imdb.startswith("nm"):
            try:
                sr = requests.get(
                    "https://www.wikidata.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": f"haswbstatement:P345={resolved_imdb}",
                        "srlimit": 1,
                        "format": "json",
                    },
                    headers=wd_headers,
                    timeout=5,
                )
                if sr.status_code == 200:
                    hits = ((sr.json().get("query") or {}).get("search")) or []
                    if hits and str(hits[0].get("title", "")).startswith("Q"):
                        wd_id = str(hits[0]["title"])
            except Exception:
                pass

        # 3. Wikidata EntityData: Wikipedia link (English or native language) + all global social platforms
        if wd_id:
            try:
                wr = requests.get(
                    f"https://www.wikidata.org/wiki/Special:EntityData/{wd_id}.json",
                    headers=wd_headers,
                    timeout=6,
                )
                if wr.status_code == 200:
                    ent = (wr.json().get("entities") or {}).get(wd_id) or {}
                    sitelinks = ent.get("sitelinks") or {}

                    # Wikipedia (prefer enwiki, else any native-language *wiki sitelink)
                    wiki_entry = sitelinks.get("enwiki")
                    wiki_lang = "EN"
                    if not wiki_entry:
                        for sk, sv in sitelinks.items():
                            if sk.endswith("wiki") and not sk.startswith("commons") and not sk.startswith("meta"):
                                wiki_entry = sv
                                wiki_lang = sk[:-4].upper()
                                break
                    if isinstance(wiki_entry, dict):
                        w_title = str(wiki_entry.get("title") or "")
                        w_url = str(wiki_entry.get("url") or "")
                        if not w_url and w_title:
                            lang_code = wiki_lang.lower()
                            w_url = f"https://{lang_code}.wikipedia.org/wiki/{quote_plus(w_title.replace(' ', '_'))}"
                        if w_url:
                            lbl = "Wikipedia" if wiki_lang == "EN" else f"Wikipedia ({wiki_lang})"
                            _add("wikipedia", lbl, w_title or "Article", w_url)

                    claims = ent.get("claims") or {}

                    def _claim_val(prop: str) -> str:
                        arr = claims.get(prop) or []
                        for c in arr:
                            v = c.get("mainsnak", {}).get("datavalue", {}).get("value")
                            if isinstance(v, str) and v.strip():
                                return v.strip()
                        return ""

                    ig_w = _claim_val("P2003").lstrip("@")
                    if ig_w:
                        _add("instagram", "Instagram", f"@{ig_w}", f"https://www.instagram.com/{ig_w}/")

                    fb_w = _claim_val("P2013").lstrip("/")
                    if fb_w:
                        _add("facebook", "Facebook", fb_w, f"https://www.facebook.com/{fb_w}")

                    yt_w = _claim_val("P2397")
                    if yt_w:
                        yt_u = f"https://www.youtube.com/channel/{yt_w}" if yt_w.startswith("UC") else f"https://www.youtube.com/@{yt_w.lstrip('@')}"
                        _add("youtube", "YouTube", "Channel" if yt_w.startswith("UC") else f"@{yt_w.lstrip('@')}", yt_u)

                    tw_w = _claim_val("P2002").lstrip("@")
                    if tw_w:
                        _add("twitter", "X / Twitter", f"@{tw_w}", f"https://x.com/{tw_w}")

                    tt_w = _claim_val("P7085").lstrip("@")
                    if tt_w:
                        _add("tiktok", "TikTok", f"@{tt_w}", f"https://www.tiktok.com/@{tt_w}")

                    th_w = _claim_val("P11892").lstrip("@")
                    if th_w:
                        _add("threads", "Threads", f"@{th_w}", f"https://www.threads.net/@{th_w}")

                    wb_w = _claim_val("P3579")
                    if wb_w:
                        wb_u = f"https://weibo.com/u/{wb_w}" if wb_w.isdigit() else f"https://weibo.com/{wb_w}"
                        _add("weibo", "Weibo", wb_w, wb_u)

                    vk_w = _claim_val("P3185")
                    if vk_w:
                        _add("vk", "VK", vk_w, f"https://vk.com/{vk_w}")

                    tg_w = _claim_val("P3789").lstrip("@")
                    if tg_w:
                        _add("telegram", "Telegram", f"@{tg_w}", f"https://t.me/{tg_w}")

                    sc_w = _claim_val("P2984").lstrip("@")
                    if sc_w:
                        _add("snapchat", "Snapchat", f"@{sc_w}", f"https://www.snapchat.com/add/{sc_w}")

                    bs_w = _claim_val("P12361").lstrip("@")
                    if bs_w:
                        _add("bluesky", "Bluesky", f"@{bs_w}", f"https://bsky.app/profile/{bs_w}")

                    li_w = _claim_val("P2035")
                    if li_w:
                        _add("linkedin", "LinkedIn", li_w, f"https://www.linkedin.com/in/{li_w}")

                    sp_w = _claim_val("P1902")
                    if sp_w:
                        _add("spotify", "Spotify", "Artist", f"https://open.spotify.com/artist/{sp_w}")

                    web_w = _claim_val("P856")
                    if web_w.startswith("http"):
                        _add("website", "Website", "Official Site", web_w)

                    _add("wikidata", "Wikidata", wd_id, f"https://www.wikidata.org/wiki/{wd_id}")
            except Exception:
                _add("wikidata", "Wikidata", wd_id, f"https://www.wikidata.org/wiki/{wd_id}")

        # Order cleanly: Wikipedia first, then major socials, regional socials, Website, Wikidata
        order = [
            "wikipedia", "instagram", "facebook", "youtube", "twitter", "tiktok",
            "threads", "weibo", "vk", "telegram", "snapchat", "bluesky",
            "linkedin", "spotify", "website", "wikidata",
        ]
        socials = [found[p] for p in order if p in found]
        if socials:
            with self._yt_lock:
                self._social_cache[key] = socials
                self._save_json_cache(self._social_cache_path, self._social_cache)
        return socials

    def _conn(self) -> sqlite3.Connection | None:
        if not self.available:
            return None
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._tls.conn = conn
        return conn

    def _enrich_direct_youtube_links(self, items: list[dict[str, Any]], max_workers: int = 16) -> None:
        """Resolves direct `https://www.youtube.com/watch?v=...` links & exact TMDB release_dates in parallel."""
        if not items:
            return

        to_fetch: list[tuple[str, dict[str, Any]]] = []
        with self._yt_lock:
            for it in items:
                tid = it.get("tmdb_id")
                mtype = str(it.get("media_type") or "")
                ttype = str(it.get("title_type") or "")
                ckey = f"{mtype or ttype}:{tid}" if tid else f"q:{it.get('title','')}:{it.get('year','')}"
                cached = self._yt_cache.get(ckey)
                has_exact_rd = len(str(it.get("release_date") or "")) >= 10
                if isinstance(cached, list) and len(cached) >= 3:
                    it["youtube_trailer_url"] = cached[0]
                    it["youtube_official_url"] = cached[1]
                    if cached[2] and not has_exact_rd:
                        it["release_date"] = cached[2]
                elif isinstance(cached, list) and len(cached) == 2 and (has_exact_rd or not tid):
                    it["youtube_trailer_url"] = cached[0]
                    it["youtube_official_url"] = cached[1]
                else:
                    to_fetch.append((ckey, it))

        if not to_fetch:
            return

        def _worker(pair: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], str, str, str]:
            ckey, it = pair
            tr_u, off_u, exact_rd = _resolve_direct_youtube_for_item(
                title=str(it.get("title") or ""),
                year=it.get("year"),
                tmdb_id=it.get("tmdb_id"),
                media_type=str(it.get("media_type") or ""),
                title_type=str(it.get("title_type") or ""),
            )
            return ckey, it, tr_u, off_u, exact_rd

        changed = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(to_fetch))) as ex:
            for ckey, it, tr_u, off_u, exact_rd in ex.map(_worker, to_fetch):
                it["youtube_trailer_url"] = tr_u
                it["youtube_official_url"] = off_u
                if exact_rd and len(str(it.get("release_date") or "")) < 10:
                    it["release_date"] = exact_rd
                if tr_u or off_u or exact_rd:
                    with self._yt_lock:
                        self._yt_cache[ckey] = [tr_u, off_u, exact_rd]
                        changed = True
        if changed:
            with self._yt_lock:
                self._save_yt_cache()

    def get_person_filmography(
        self,
        tmdb_person_id: int,
        max_movies: int | None = None,
        max_tv: int | None = None,
        max_other: int | None = None,
        resolve_youtube: bool = True,
    ) -> dict[str, Any] | None:
        conn = self._conn()
        if conn is None:
            return None
        try:
            prow = conn.execute(
                "SELECT nconst, birthday, birth_year, death_year FROM persons WHERE tmdb_person_id = ?",
                (int(tmdb_person_id),),
            ).fetchone()
            person_nconst = str(prow["nconst"] or "").strip() if prow else ""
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
                    c.title_key, c.category, c.characters, c.episode_count,
                    t.tconst, t.tmdb_id, t.media_type, t.title_type, t.primary_title,
                    t.start_year, t.end_year, t.release_date, t.imdb_rating, t.imdb_votes,
                    t.imdb_url, t.tmdb_url, t.poster_url
                FROM credits c
                JOIN titles t ON t.title_key = c.title_key
                WHERE c.tmdb_person_id = ?
                ORDER BY COALESCE(t.start_year, 0) DESC, COALESCE(t.imdb_votes, 0) DESC
                """,
                (int(tmdb_person_id),),
            ).fetchall()

            # Group multiple roles on the exact same title (e.g. actor + producer) into one clean entry
            grouped: dict[str, dict[str, Any]] = {}
            for r in rows:
                tkey = str(r["title_key"])
                role_val = str(r["category"] or "cast").strip()
                char_val = str(r["characters"] or "").strip()
                eps_val = int(r["episode_count"] or 0)

                existing = grouped.get(tkey)
                if existing is not None:
                    if role_val and role_val not in existing["_roles"]:
                        existing["_roles"].append(role_val)
                        existing["role"] = ", ".join(existing["_roles"])
                    if char_val and char_val not in existing["_chars"]:
                        existing["_chars"].append(char_val)
                        existing["character"] = ", ".join(existing["_chars"])
                    if eps_val > existing["episodes"]:
                        existing["episodes"] = eps_val
                    continue

                tt = r["title_type"] or ""
                mtype = r["media_type"] or ""
                is_tv = mtype == "tv" or tt in ("tvSeries", "tvMiniSeries")
                t_tid = r["tmdb_id"]
                t_imdb = str(r["tconst"] or "").strip()
                if is_tv:
                    vix_tmdb = f"https://vixsrc.to/tv/{int(t_tid)}/1/1" if t_tid else ""
                    vix_imdb = f"https://vixsrc.to/tv/{t_imdb}/1/1" if t_imdb else ""
                    prime_tmdb = f"https://primesrc.me/embed/tv?tmdb={int(t_tid)}&season=1&episode=1" if t_tid else ""
                    prime_imdb = f"https://primesrc.me/embed/tv?imdb={t_imdb}&season=1&episode=1" if t_imdb else ""
                else:
                    vix_tmdb = f"https://vixsrc.to/movie/{int(t_tid)}" if t_tid else ""
                    vix_imdb = f"https://vixsrc.to/movie/{t_imdb}" if t_imdb else ""
                    prime_tmdb = f"https://primesrc.me/embed/movie?tmdb={int(t_tid)}" if t_tid else ""
                    prime_imdb = f"https://primesrc.me/embed/movie?imdb={t_imdb}" if t_imdb else ""
                grouped[tkey] = {
                    "title": r["primary_title"] or "Unknown",
                    "year": r["start_year"],
                    "end_year": r["end_year"],
                    "release_date": str(r["release_date"] or "").strip(),
                    "tmdb_id": t_tid,
                    "imdb_id": t_imdb,
                    "media_type": mtype,
                    "title_type": tt,
                    "role": role_val,
                    "character": char_val,
                    "episodes": eps_val,
                    "imdb_rating": r["imdb_rating"],
                    "imdb_votes": int(r["imdb_votes"] or 0),
                    "poster_url": r["poster_url"] or "",
                    "imdb_url": r["imdb_url"] or "",
                    "tmdb_url": r["tmdb_url"] or "",
                    "stream_tmdb_url": vix_tmdb,
                    "stream_imdb_url": vix_imdb,
                    "primesrc_tmdb_url": prime_tmdb,
                    "primesrc_imdb_url": prime_imdb,
                    "youtube_trailer_url": "",
                    "youtube_official_url": "",
                    "_roles": [role_val] if role_val else [],
                    "_chars": [char_val] if char_val else [],
                }

            movies: list[dict[str, Any]] = []
            tv_shows: list[dict[str, Any]] = []
            other: list[dict[str, Any]] = []

            for item in grouped.values():
                item.pop("_roles", None)
                item.pop("_chars", None)
                tt = item["title_type"]
                if tt in ("movie", "tvMovie"):
                    if max_movies is None or len(movies) < max_movies:
                        movies.append(item)
                elif tt in ("tvSeries", "tvMiniSeries"):
                    if max_tv is None or len(tv_shows) < max_tv:
                        tv_shows.append(item)
                else:
                    if max_other is None or len(other) < max_other:
                        other.append(item)

            if resolve_youtube:
                # Apply cached YouTube/release_date immediately to ALL career items,
                # and live-fetch the newest/most-notable titles in parallel so huge 400+ filmographies stay fast.
                priority = movies[:40] + tv_shows[:25] + other[:15]
                self._enrich_direct_youtube_links(priority, max_workers=20)
                with self._yt_lock:
                    for it in movies[40:] + tv_shows[25:] + other[15:]:
                        tid = it.get("tmdb_id")
                        ckey = f"{it.get('media_type') or it.get('title_type')}:{tid}" if tid else f"q:{it.get('title','')}:{it.get('year','')}"
                        cached = self._yt_cache.get(ckey)
                        if isinstance(cached, list) and len(cached) >= 2:
                            it["youtube_trailer_url"] = cached[0]
                            it["youtube_official_url"] = cached[1]
                            if len(cached) >= 3 and cached[2] and len(str(it.get("release_date") or "")) < 10:
                                it["release_date"] = cached[2]

            def _latest_key(x: dict[str, Any]) -> tuple[int, str, float]:
                yr = int(x.get("year") or 0)
                rd = str(x.get("release_date") or "")
                rd_sort = rd[:10] if len(rd) >= 10 else f"{yr:04d}-00-00"
                return (yr, rd_sort, float(x.get("imdb_rating") or 0.0))

            movies.sort(key=_latest_key, reverse=True)
            tv_shows.sort(key=_latest_key, reverse=True)
            other.sort(key=_latest_key, reverse=True)

            # Latest 5 Movies (newest release dates first: e.g. 2027, 2026, 2026, 2025...)
            seen_top: set[str] = set()
            top_5_movies: list[dict[str, Any]] = []
            for m in movies:
                tk = str(m.get("imdb_id") or m.get("tmdb_id") or m.get("title") or "").lower()
                if tk in seen_top:
                    continue
                seen_top.add(tk)
                top_5_movies.append(m)
                if len(top_5_movies) >= 5:
                    break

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

            socials = self.get_person_socials(tmdb_person_id, imdb_id=person_nconst) if resolve_youtube else []

            return {
                "person_info": person_info,
                "socials": socials,
                "summary": summary,
                "top_5_movies": top_5_movies,
                "movies": movies,
                "tv_shows": tv_shows,
                "other": other,
            }
        except sqlite3.Error as exc:
            log.warning("Filmography lookup error for tmdb_id=%s: %s", tmdb_person_id, exc)
            return None

    def identify_common_titles(
        self,
        matched_people: list[dict[str, Any]],
        top_n: int = 8,
        resolve_youtube: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Given 2+ matched people from an image or video, finds all Movies, TV Shows, or Other
        entertainment titles where multiple matched people worked together, and ranks them with
        a probability percentage (`probability_pct`) based on cast overlap, acting roles,
        title type, IMDb popularity, and face-match confidence.
        """
        conn = self._conn()
        if conn is None or not matched_people:
            return []

        # Deduplicate matched people by tmdb_id
        by_tid: dict[int, dict[str, Any]] = {}
        for p in matched_people:
            tid = p.get("tmdb_id")
            if tid is None:
                continue
            tid_i = int(tid)
            sim = float(p.get("similarity", float(p.get("confidence_pct", p.get("confidence", 0.5))) / (100.0 if float(p.get("confidence_pct", 0.0)) > 1.0 else 1.0)))
            if tid_i not in by_tid or sim > by_tid[tid_i]["sim"]:
                by_tid[tid_i] = {"tmdb_id": tid_i, "name": str(p.get("name") or f"TMDB #{tid_i}"), "sim": sim}

        if len(by_tid) < 2:
            return []

        tids = list(by_tid.keys())
        total_matched = len(tids)
        placeholders = ",".join("?" * len(tids))

        try:
            rows = conn.execute(
                f"""
                SELECT
                    c.title_key, c.tmdb_person_id, c.category, c.characters,
                    t.tconst, t.tmdb_id, t.media_type, t.title_type, t.primary_title,
                    t.start_year, t.end_year, t.release_date, t.imdb_rating, t.imdb_votes,
                    t.imdb_url, t.tmdb_url, t.poster_url
                FROM credits c
                JOIN titles t ON t.title_key = c.title_key
                WHERE c.tmdb_person_id IN ({placeholders})
                """,
                tids,
            ).fetchall()
        except sqlite3.Error as exc:
            log.warning("Common titles lookup error: %s", exc)
            return []

        # Group credits by title_key
        titles_map: dict[str, dict[str, Any]] = {}
        for r in rows:
            tkey = str(r["title_key"])
            pid = int(r["tmdb_person_id"])
            cat = str(r["category"] or "cast").strip().lower()
            char = str(r["characters"] or "").strip()

            entry = titles_map.get(tkey)
            if entry is None:
                tt = r["title_type"] or ""
                mtype = r["media_type"] or ""
                is_tv = mtype == "tv" or tt in ("tvSeries", "tvMiniSeries")
                t_tid = r["tmdb_id"]
                t_imdb = str(r["tconst"] or "").strip()
                entry = {
                    "title_key": tkey,
                    "title": r["primary_title"] or "Unknown",
                    "year": r["start_year"],
                    "end_year": r["end_year"],
                    "release_date": str(r["release_date"] or "").strip(),
                    "tmdb_id": t_tid,
                    "imdb_id": t_imdb,
                    "media_type": mtype,
                    "title_type": tt,
                    "imdb_rating": r["imdb_rating"],
                    "imdb_votes": int(r["imdb_votes"] or 0),
                    "poster_url": r["poster_url"] or "",
                    "imdb_url": r["imdb_url"] or "",
                    "tmdb_url": r["tmdb_url"] or "",
                    "stream_tmdb_url": (f"https://vixsrc.to/tv/{int(t_tid)}/1/1" if is_tv else f"https://vixsrc.to/movie/{int(t_tid)}") if t_tid else "",
                    "stream_imdb_url": (f"https://vixsrc.to/tv/{t_imdb}/1/1" if is_tv else f"https://vixsrc.to/movie/{t_imdb}") if t_imdb else "",
                    "primesrc_tmdb_url": (f"https://primesrc.me/embed/tv?tmdb={int(t_tid)}&season=1&episode=1" if is_tv else f"https://primesrc.me/embed/movie?tmdb={int(t_tid)}") if t_tid else "",
                    "primesrc_imdb_url": (f"https://primesrc.me/embed/tv?imdb={t_imdb}&season=1&episode=1" if is_tv else f"https://primesrc.me/embed/movie?imdb={t_imdb}") if t_imdb else "",
                    "youtube_trailer_url": "",
                    "youtube_official_url": "",
                    "_cast_by_pid": {},
                }
                titles_map[tkey] = entry

            cinfo = entry["_cast_by_pid"].get(pid)
            if cinfo is None:
                entry["_cast_by_pid"][pid] = {
                    "tmdb_id": pid,
                    "name": by_tid[pid]["name"],
                    "sim": by_tid[pid]["sim"],
                    "roles": [cat] if cat else [],
                    "characters": [char] if char else [],
                }
            else:
                if cat and cat not in cinfo["roles"]:
                    cinfo["roles"].append(cat)
                if char and char not in cinfo["characters"]:
                    cinfo["characters"].append(char)

        # Keep titles with >= 2 matched people and compute likelihood score
        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in titles_map.values():
            cast_dict = entry.pop("_cast_by_pid")
            m_cnt = len(cast_dict)
            if m_cnt < 2:
                continue

            acting_cnt = 0
            non_archive_cnt = 0
            sims: list[float] = []
            matched_cast: list[dict[str, str]] = []
            for cinfo in sorted(cast_dict.values(), key=lambda x: x["sim"], reverse=True):
                roles_lo = [rl.lower() for rl in cinfo["roles"]]
                is_acting = any(rl in ("actor", "actress", "cast") for rl in roles_lo)
                is_archive_only = all(rl in ("archive_footage", "archive_sound", "self") for rl in roles_lo)
                if is_acting:
                    acting_cnt += 1
                if not is_archive_only:
                    non_archive_cnt += 1
                sims.append(cinfo["sim"])
                matched_cast.append({
                    "name": cinfo["name"],
                    "role": ", ".join(r.replace("_", " ").title() for r in cinfo["roles"]),
                    "character": ", ".join(cinfo["characters"]),
                })

            tt = entry["title_type"]
            if tt in ("movie", "tvMovie"):
                type_bonus = 1.35
            elif tt in ("tvSeries", "tvMiniSeries"):
                type_bonus = 1.05
            elif tt in ("short", "tvSpecial"):
                type_bonus = 0.45
            else:
                type_bonus = 0.0

            overlap_ratio = m_cnt / total_matched
            acting_ratio = acting_cnt / total_matched
            non_arch_ratio = non_archive_cnt / total_matched
            votes_score = math.log10(max(1, entry["imdb_votes"]) + 10.0)
            avg_sim = sum(sims) / max(1, len(sims))

            # Penalize pure talk-show / archive-footage compilations when real movies/shows exist
            score = (
                4.8 * overlap_ratio
                + 3.6 * acting_ratio
                + 1.0 * non_arch_ratio
                + type_bonus
                + 0.55 * votes_score
                + 1.0 * avg_sim
            )

            entry["matched_count"] = m_cnt
            entry["total_matched"] = total_matched
            entry["acting_count"] = acting_cnt
            entry["matched_cast"] = matched_cast
            entry["_raw_score"] = score
            scored.append((score, entry))

        if not scored:
            return []

        scored.sort(key=lambda x: (x[0], x[1]["matched_count"], x[1]["imdb_votes"]), reverse=True)
        top_items = [e for _, e in scored[:top_n]]

        # Softmax probability distribution over top candidates (temperature = 0.85 for sharp winner separation)
        max_s = max(e["_raw_score"] for e in top_items)
        exps = [math.exp((e["_raw_score"] - max_s) / 0.85) for e in top_items]
        sum_exp = sum(exps) or 1.0
        for e, ex_v in zip(top_items, exps):
            e["probability_pct"] = round(min(99.9, max(0.1, (ex_v / sum_exp) * 100.0)), 1)
            e.pop("_raw_score", None)

        if resolve_youtube:
            self._enrich_direct_youtube_links(top_items[:5], max_workers=8)

        return top_items
