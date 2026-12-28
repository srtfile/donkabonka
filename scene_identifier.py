"""
scene_identifier.py — 100% Non-AI, Deterministic Movie / TV Show / Entertainment Scene Identifier.

Combines ALL non-AI signals on top of `face_index.npz` + `entertainment.db` + TMDB backdrops:
  1. Multi-Actor Cast Intersection (2+ matched characters -> shared credits in entertainment.db)
  2. Single-Actor Candidate Shortlist (1 matched character -> top candidate movies/TV shows)
  3. Classical Computer Vision Visual Scene / Backdrop Matching (OpenCV, ZERO AI):
       - ORB keypoint geometric matching (Lowe ratio test)
       - 3D HSV color-grading & lighting histogram correlation
       - Sobel edge-gradient spatial composition similarity
       - 64-bit Perceptual dHash similarity
  4. Clip / Source Metadata & Title Matching (local filename, YouTube oEmbed/title, Google Drive
     filename, URL path -> SQLite `titles` lookup + visual backdrop verification; works even with 0 faces!)

Default OFF unless the user explicitly checks "Identify Movie/Show Scene" (GUI / CLI `--identify-scene` / GitHub Action input).
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import requests

from filmography_db import FilmographyDB, TMDB_API_KEY

log = logging.getLogger("entface.scene")

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_STOP_WORDS = {
    "official", "trailer", "teaser", "clip", "scene", "movie", "film", "full", "hd", "4k", "1080p",
    "720p", "480p", "uhd", "bluray", "webrip", "web", "dl", "x264", "x265", "hevc", "aac", "mp4",
    "mkv", "avi", "mov", "webm", "primesrc", "vixsrc", "youtube", "video", "ending", "opening",
    "fight", "best", "moments", "part", "episode", "season", "ep", "s01", "e01", "watch", "online",
    "free", "sub", "dub", "eng", "hindi", "dual", "audio", "the", "and", "of", "in", "to", "a",
}


class VisualSignature:
    """Pure OpenCV classical visual descriptor (ZERO AI / ZERO neural nets)."""

    __slots__ = ("hsv_hist", "edge_vec", "dhash", "orb_des")

    def __init__(
        self,
        hsv_hist: np.ndarray,
        edge_vec: np.ndarray,
        dhash: np.ndarray,
        orb_des: np.ndarray | None,
    ):
        self.hsv_hist = hsv_hist
        self.edge_vec = edge_vec
        self.dhash = dhash
        self.orb_des = orb_des


def extract_visual_signature(bgr_img: np.ndarray) -> VisualSignature | None:
    """Computes HSV color-grading histogram, Sobel edge structure, dHash, and ORB descriptors."""
    if bgr_img is None or bgr_img.size == 0:
        return None
    try:
        # Standardize size for fast, consistent comparison
        small = cv2.resize(bgr_img, (320, 180), interpolation=cv2.INTER_AREA)

        # 1. 3D HSV color-grading histogram (12 H x 6 S x 6 V = 432 bins)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
        hsv_hist = hist.reshape(-1).astype(np.float32)

        # 2. 16x16 Sobel edge-magnitude spatial composition descriptor
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        edge_small = cv2.resize(mag, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)
        enorm = float(np.linalg.norm(edge_small))
        edge_vec = (edge_small / enorm) if enorm > 1e-8 else edge_small

        # 3. 64-bit Perceptual dHash
        dh_img = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        dhash = (dh_img[:, 1:] > dh_img[:, :-1]).reshape(-1)

        # 4. ORB keypoints/descriptors (geometric scene match)
        orb = cv2.ORB_create(nfeatures=250)
        _kps, orb_des = orb.detectAndCompute(gray, None)

        return VisualSignature(hsv_hist=hsv_hist, edge_vec=edge_vec, dhash=dhash, orb_des=orb_des)
    except Exception:
        return None


def compare_visual_signatures(a: VisualSignature, b: VisualSignature) -> float:
    """Returns deterministic visual similarity in [0.0, 1.0]."""
    # Color grading cosine similarity
    color_sim = float(np.clip(np.dot(a.hsv_hist, b.hsv_hist), 0.0, 1.0))

    # Spatial edge composition similarity
    edge_sim = float(np.clip(np.dot(a.edge_vec, b.edge_vec), 0.0, 1.0))

    # dHash Hamming similarity
    hamming = int(np.count_nonzero(a.dhash != b.dhash))
    dhash_sim = max(0.0, 1.0 - (hamming / 64.0))

    # ORB geometric keypoint matching (Lowe ratio test)
    orb_sim = 0.0
    if a.orb_des is not None and b.orb_des is not None and len(a.orb_des) >= 8 and len(b.orb_des) >= 8:
        try:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(a.orb_des, b.orb_des, k=2)
            good = 0
            for pair in matches:
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                    good += 1
            denom = min(len(a.orb_des), len(b.orb_des), 120)
            orb_sim = min(1.0, good / max(12.0, denom * 0.25))
        except Exception:
            orb_sim = 0.0

    # Weighted fusion: ORB exact geometry shines on real stills/backdrops; color+edge+dHash cover framing/palette
    return float(0.40 * orb_sim + 0.30 * color_sim + 0.18 * edge_sim + 0.12 * dhash_sim)


def fetch_youtube_oembed_title(url: str) -> str:
    """Fast, zero-AI YouTube title lookup via public oEmbed JSON (no API key needed)."""
    if not url or ("youtube.com" not in url.lower() and "youtu.be" not in url.lower()):
        return ""
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            headers={"User-Agent": _UA},
            timeout=5,
        )
        if r.status_code == 200:
            return str(r.json().get("title") or "").strip()
    except Exception:
        pass
    return ""


def parse_title_and_year_hint(raw_hint: str) -> tuple[str, int | None]:
    """Extracts a clean movie/show title query and optional release year from a filename, URL, or YouTube title."""
    text = unquote(str(raw_hint or "").strip())
    if not text:
        return "", None

    # If it's a URL, take the filename/slug part unless it's a watch URL
    if text.lower().startswith(("http://", "https://")):
        parsed = urlparse(text)
        slug = Path(parsed.path).stem
        if slug.lower() in ("watch", "master", "index", "view", "preview", "embed", ""):
            return "", None
        text = slug
    else:
        text = Path(text).stem

    # Extract 4-digit year (1920..2029)
    year: int | None = None
    m_yr = re.search(r"\b(19[2-9]\d|20[0-2]\d)\b", text)
    if m_yr:
        year = int(m_yr.group(1))

    # Strip bracketed noise like [1080p], (Official Trailer), etc.
    cleaned = re.sub(r"[\[\(][^\]\)]*[\]\)]", " ", text)
    cleaned = re.sub(r"[._\-|:/\\]+", " ", cleaned)
    cleaned = re.sub(r"\b(19[2-9]\d|20[0-2]\d)\b", " ", cleaned)
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9']+", cleaned) if tok.lower() not in _STOP_WORDS and len(tok) > 1]
    if not tokens:
        return "", year
    return " ".join(tokens[:6]), year


class SceneIdentifier:
    """
    100% Non-AI Movie / TV Show / Entertainment Scene Identifier.
    Fuses cast intersection + single-actor filmography + OpenCV visual scene/backdrop matching + source title metadata.
    """

    def __init__(self, filmography_db: FilmographyDB):
        self.db = filmography_db
        self._img_sig_cache: dict[str, VisualSignature | None] = {}

    def _download_sig(self, img_url: str) -> VisualSignature | None:
        if not img_url:
            return None
        if img_url in self._img_sig_cache:
            return self._img_sig_cache[img_url]
        # Prefer w300/w500 for fast download
        url = img_url.replace("/t/p/original/", "/t/p/w500/").replace("/t/p/w185/", "/t/p/w342/")
        try:
            r = requests.get(url, headers={"User-Agent": _UA}, timeout=5)
            if r.status_code == 200 and r.content:
                buf = np.frombuffer(r.content, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                sig = extract_visual_signature(bgr) if bgr is not None else None
                self._img_sig_cache[img_url] = sig
                return sig
        except Exception:
            pass
        self._img_sig_cache[img_url] = None
        return None

    def _get_candidate_image_urls(self, candidate: dict[str, Any], fetch_tmdb_stills: bool = False) -> list[str]:
        urls: list[str] = []
        if candidate.get("backdrop_url"):
            urls.append(str(candidate["backdrop_url"]))
        if candidate.get("poster_url"):
            urls.append(str(candidate["poster_url"]))
        if fetch_tmdb_stills and candidate.get("tmdb_id") and TMDB_API_KEY:
            is_tv = candidate.get("media_type") == "tv" or candidate.get("title_type") in ("tvSeries", "tvMiniSeries")
            ep = "tv" if is_tv else "movie"
            try:
                r = requests.get(
                    f"https://api.themoviedb.org/3/{ep}/{int(candidate['tmdb_id'])}/images",
                    params={"api_key": TMDB_API_KEY},
                    headers={"User-Agent": _UA},
                    timeout=4,
                )
                if r.status_code == 200:
                    bds = (r.json().get("backdrops") or [])[:3]
                    for b in bds:
                        fp = b.get("file_path")
                        if fp:
                            u = f"https://image.tmdb.org/t/p/w500{fp}"
                            if u not in urls:
                                urls.append(u)
            except Exception:
                pass
        return urls[:4]

    def _build_title_entry_from_row(self, r: Any) -> dict[str, Any]:
        tt = r["title_type"] or ""
        mtype = r["media_type"] or ""
        is_tv = mtype == "tv" or tt in ("tvSeries", "tvMiniSeries")
        t_tid = r["tmdb_id"]
        t_imdb = str(r["tconst"] or "").strip()
        return {
            "title_key": str(r["title_key"]),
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
            "backdrop_url": r["backdrop_url"] or "",
            "imdb_url": r["imdb_url"] or "",
            "tmdb_url": r["tmdb_url"] or "",
            "stream_tmdb_url": (f"https://vixsrc.to/tv/{int(t_tid)}/1/1" if is_tv else f"https://vixsrc.to/movie/{int(t_tid)}") if t_tid else "",
            "stream_imdb_url": (f"https://vixsrc.to/tv/{t_imdb}/1/1" if is_tv else f"https://vixsrc.to/movie/{t_imdb}") if t_imdb else "",
            "primesrc_tmdb_url": (f"https://primesrc.me/embed/tv?tmdb={int(t_tid)}&season=1&episode=1" if is_tv else f"https://primesrc.me/embed/movie?tmdb={int(t_tid)}") if t_tid else "",
            "primesrc_imdb_url": (f"https://primesrc.me/embed/tv?imdb={t_imdb}&season=1&episode=1" if is_tv else f"https://primesrc.me/embed/movie?imdb={t_imdb}") if t_imdb else "",
            "youtube_trailer_url": "",
            "youtube_official_url": "",
            "matched_cast": [],
            "matched_count": 0,
            "total_matched": 0,
            "acting_count": 0,
        }

    def _query_titles_by_text(self, query: str, year: int | None = None, limit: int = 10) -> list[dict[str, Any]]:
        conn = self.db._conn()
        if conn is None or not query:
            return []
        try:
            words = [w for w in query.split() if len(w) >= 2]
            if not words:
                return []
            # Build progressively looser LIKE queries (exact phrase first, then all significant words)
            like_phrase = f"%{query}%"
            rows = conn.execute(
                """
                SELECT title_key, tconst, tmdb_id, media_type, title_type, primary_title,
                       start_year, end_year, release_date, imdb_rating, imdb_votes,
                       poster_url, backdrop_url, imdb_url, tmdb_url
                FROM titles
                WHERE lower(primary_title) LIKE lower(?)
                ORDER BY
                    CASE WHEN ? IS NOT NULL AND start_year = ? THEN 0 ELSE 1 END,
                    COALESCE(imdb_votes, 0) DESC
                LIMIT ?
                """,
                (like_phrase, year, year, limit),
            ).fetchall()

            if not rows and len(words) >= 2:
                conds = " AND ".join(["lower(primary_title) LIKE lower(?)"] * min(3, len(words)))
                params: list[Any] = [f"%{w}%" for w in words[:3]] + [year, year, limit]
                rows = conn.execute(
                    f"""
                    SELECT title_key, tconst, tmdb_id, media_type, title_type, primary_title,
                           start_year, end_year, release_date, imdb_rating, imdb_votes,
                           poster_url, backdrop_url, imdb_url, tmdb_url
                    FROM titles
                    WHERE {conds}
                    ORDER BY
                        CASE WHEN ? IS NOT NULL AND start_year = ? THEN 0 ELSE 1 END,
                        COALESCE(imdb_votes, 0) DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()

            return [self._build_title_entry_from_row(r) for r in rows]
        except Exception as exc:
            log.warning("Title text query error: %s", exc)
            return []

    def _query_single_actor_candidates(self, person: dict[str, Any], limit: int = 24) -> list[dict[str, Any]]:
        conn = self.db._conn()
        tid = person.get("tmdb_id")
        if conn is None or tid is None:
            return []
        try:
            rows = conn.execute(
                """
                SELECT
                    c.category, c.characters,
                    t.title_key, t.tconst, t.tmdb_id, t.media_type, t.title_type, t.primary_title,
                    t.start_year, t.end_year, t.release_date, t.imdb_rating, t.imdb_votes,
                    t.poster_url, t.backdrop_url, t.imdb_url, t.tmdb_url
                FROM credits c
                JOIN titles t ON t.title_key = c.title_key
                WHERE c.tmdb_person_id = ?
                  AND t.title_type IN ('movie', 'tvMovie', 'tvSeries', 'tvMiniSeries')
                ORDER BY
                    CASE WHEN lower(COALESCE(c.category,'')) IN ('actor','actress','cast') THEN 0 ELSE 1 END,
                    COALESCE(t.imdb_votes, 0) DESC
                LIMIT ?
                """,
                (int(tid), limit),
            ).fetchall()
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            pname = str(person.get("name") or f"TMDB #{tid}")
            for r in rows:
                tkey = str(r["title_key"])
                if tkey in seen:
                    continue
                seen.add(tkey)
                e = self._build_title_entry_from_row(r)
                cat = str(r["category"] or "cast")
                ch = str(r["characters"] or "").strip()
                e["matched_cast"] = [{"name": pname, "role": cat.replace("_", " ").title(), "character": ch}]
                e["matched_count"] = 1
                e["total_matched"] = 1
                e["acting_count"] = 1 if cat.lower() in ("actor", "actress", "cast") else 0
                out.append(e)
            return out
        except Exception as exc:
            log.warning("Single-actor candidate query error: %s", exc)
            return []

    def identify_scene(
        self,
        matched_people: list[dict[str, Any]],
        scene_frames_bgr: list[np.ndarray],
        source_hint: str = "",
        source_url: str = "",
        top_n: int = 6,
    ) -> list[dict[str, Any]]:
        """
        Identifies the exact Movie, TV Show, or Entertainment title from an image or video clip
        using 100% deterministic non-AI signals (cast intersection + single-actor filmography +
        OpenCV visual backdrop/still matching + filename/YouTube/Google Drive title hints).
        """
        if not self.db.available:
            return []

        # Deduplicate matched people
        unique_people: dict[int, dict[str, Any]] = {}
        for p in matched_people:
            if p.get("matched", True) and p.get("tmdb_id") is not None:
                tid = int(p["tmdb_id"])
                if tid not in unique_people:
                    unique_people[tid] = p
        people_list = list(unique_people.values())

        candidates_by_key: dict[str, dict[str, Any]] = {}

        # Signal 1: Multi-Actor Cast Intersection (2+ matched characters)
        if len(people_list) >= 2:
            common = self.db.identify_common_titles(people_list, top_n=12, resolve_youtube=False)
            for c in common:
                tk = str(c.get("title_key") or c.get("imdb_id") or c.get("tmdb_id") or c.get("title"))
                c["_cast_score"] = (
                    4.8 * (c["matched_count"] / max(1, c["total_matched"]))
                    + 3.6 * (c["acting_count"] / max(1, c["total_matched"]))
                )
                c["_title_match_bonus"] = 0.0
                # Fetch backdrop_url from DB if missing
                if not c.get("backdrop_url") and c.get("title_key"):
                    conn = self.db._conn()
                    if conn:
                        row = conn.execute("SELECT backdrop_url FROM titles WHERE title_key=?", (c["title_key"],)).fetchone()
                        if row and row["backdrop_url"]:
                            c["backdrop_url"] = row["backdrop_url"]
                candidates_by_key[tk] = c

        # Signal 2: Single-Actor Filmography Shortlist (when only 1 actor matched, or no shared titles found)
        if len(people_list) == 1 or (len(people_list) >= 2 and not candidates_by_key):
            for p in people_list[:2]:
                for c in self._query_single_actor_candidates(p, limit=24):
                    tk = c["title_key"]
                    if tk not in candidates_by_key:
                        c["_cast_score"] = 2.4 if c["acting_count"] else 1.0
                        c["_title_match_bonus"] = 0.0
                        candidates_by_key[tk] = c

        # Signal 3: Source / Clip Metadata Title Hint (YouTube oEmbed, Google Drive filename, local filename)
        yt_title = fetch_youtube_oembed_title(source_url) if source_url else ""
        combined_hint = yt_title or source_hint or source_url
        hint_query, hint_year = parse_title_and_year_hint(combined_hint)
        if hint_query:
            hint_hits = self._query_titles_by_text(hint_query, year=hint_year, limit=8)
            for idx_h, h in enumerate(hint_hits):
                tk = h["title_key"]
                yr_bonus = 2.2 if (hint_year and h.get("year") == hint_year) else 0.0
                rank_bonus = max(1.0, 4.2 - idx_h * 0.5) + yr_bonus
                if tk in candidates_by_key:
                    candidates_by_key[tk]["_title_match_bonus"] = max(candidates_by_key[tk].get("_title_match_bonus", 0.0), rank_bonus)
                else:
                    h["_cast_score"] = 0.0
                    h["_title_match_bonus"] = rank_bonus
                    candidates_by_key[tk] = h

        if not candidates_by_key:
            return []

        # Signal 4: Classical OpenCV Visual Scene / Backdrop Matching (ZERO AI!)
        query_sigs: list[VisualSignature] = []
        for fr in scene_frames_bgr[:6]:
            sig = extract_visual_signature(fr)
            if sig is not None:
                query_sigs.append(sig)

        cand_list = list(candidates_by_key.values())
        if query_sigs:
            # Fetch candidate backdrops/posters in parallel and compute best visual similarity
            def _score_visual(c: dict[str, Any]) -> tuple[dict[str, Any], float]:
                # Fetch extra TMDB stills only for top few candidates (fast!)
                fetch_stills = len(cand_list) <= 12 or c.get("_cast_score", 0.0) >= 2.0 or c.get("_title_match_bonus", 0.0) >= 3.0
                img_urls = self._get_candidate_image_urls(c, fetch_tmdb_stills=fetch_stills)
                best_sim = 0.0
                for u in img_urls:
                    csig = self._download_sig(u)
                    if csig is None:
                        continue
                    for qsig in query_sigs:
                        s = compare_visual_signatures(qsig, csig)
                        if s > best_sim:
                            best_sim = s
                return c, best_sim

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(cand_list))) as ex:
                for c, vsim in ex.map(_score_visual, cand_list):
                    c["visual_sim"] = round(vsim, 3)
        else:
            for c in cand_list:
                c["visual_sim"] = 0.0

        # Final deterministic multi-signal fusion
        for c in cand_list:
            tt = c.get("title_type") or ""
            type_bonus = 1.2 if tt in ("movie", "tvMovie") else (0.95 if tt in ("tvSeries", "tvMiniSeries") else 0.3)
            votes_score = math.log10(max(1, int(c.get("imdb_votes") or 0)) + 10.0)
            vsim = float(c.get("visual_sim") or 0.0)

            # Visual similarity gets strong weight especially when only 1 actor (or 0 actors) matched
            vis_weight = 7.5 if c.get("matched_count", 0) <= 1 else 4.0
            total_score = (
                float(c.get("_cast_score", 0.0))
                + float(c.get("_title_match_bonus", 0.0))
                + vis_weight * vsim
                + type_bonus
                + 0.45 * votes_score
            )
            c["_final_score"] = total_score

            reasons: list[str] = []
            if c.get("matched_count", 0) >= 2:
                reasons.append(f"{c['matched_count']}/{c['total_matched']} matched cast")
            elif c.get("matched_count", 0) == 1:
                reasons.append("Matched actor credit")
            if vsim >= 0.25:
                reasons.append(f"Visual match {int(round(vsim * 100))}%")
            if c.get("_title_match_bonus", 0.0) > 0:
                reasons.append("Clip/Title metadata match")
            c["match_reasons"] = reasons

        cand_list.sort(key=lambda x: (x["_final_score"], x.get("matched_count", 0), x.get("visual_sim", 0.0)), reverse=True)
        top_items = cand_list[:top_n]

        # Softmax probability distribution
        max_s = max(x["_final_score"] for x in top_items)
        exps = [math.exp((x["_final_score"] - max_s) / 0.90) for x in top_items]
        sum_exp = sum(exps) or 1.0
        for x, ex_v in zip(top_items, exps):
            x["probability_pct"] = round(min(99.9, max(0.1, (ex_v / sum_exp) * 100.0)), 1)
            x.pop("_final_score", None)
            x.pop("_cast_score", None)
            x.pop("_title_match_bonus", None)

        # Enrich direct YouTube trailers + exact TMDB release dates for the top identified titles
        self.db._enrich_direct_youtube_links(top_items[:5], max_workers=8)
        return top_items
