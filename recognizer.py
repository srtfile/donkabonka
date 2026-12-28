"""
Entertainment Industry Face Recognition — Advanced 512-D ArcFace Image & Video Recognizer

Recognizes entertainment industry professionals (actors, actresses, directors, writers, etc.)
in:
  1. Local photos / screenshots AND online image URLs (.jpg, .png, .webp, .bmp)
  2. Offline local videos (.mp4, .mkv, .avi, .mov, .webm)
  3. Online video URLs (YouTube, Vimeo, direct MP4 URLs, and HLS .m3u8 streams)

Advanced Matching Features:
  - YuNet 5-point landmark alignment + 512-D ArcFace ResNet-50 (`w600k_r50.onnx`) + flip TTA
  - Small-face ROI upscaling & anatomical geometry + sharpness quality scoring
  - Vectorized top-K cosine similarity + cohort hubness rejection & distinct-person margin checks
  - Multi-frame face clustering + quality-weighted 512-D ArcFace centroid matching for videos
  - Direct parallel HLS (.m3u8) segment sampling (no need to download full videos)

Usage:
  python recognizer.py --image "https://example.com/photo.jpg"
  python recognizer.py --video clip.mp4 --interval 2.0
  python recognizer.py --url "https://www.youtube.com/watch?v=..." --interval 2.0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import difflib
import json
import logging
import os
import re
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from embed_resolver import resolve_embed_stream
from face_engine import EMBEDDING_DIM, FaceEngine
from filmography_db import FilmographyDB
from html_report import generate_html_report
from scene_identifier import SceneIdentifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.recognizer")

# Cohort & margin thresholds tuned for 512-D ArcFace (w600k_r50)
HARD_MIN_SIM = 0.34
STRONG_MARGIN = 0.045
MIN_DISTINCT_MARGIN = 0.025
MAX_HUBNESS_BG10 = 0.48
MIN_COHORT_LIFT = 0.08
VIDEO_MIN_COHORT_LIFT = 0.11

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class FaceMatch:
    tmdb_id: int | None
    name: str
    profession: str
    country: str
    imdb_id: str | None
    confidence: float
    bbox: tuple[int, int, int, int]
    profile_url: str | None = None
    local_photo: str | None = None
    top_works: list[dict[str, Any]] = field(default_factory=list)
    closest_name: str | None = None
    face_crop_jpg: bytes | None = None
    filmography: dict[str, Any] | None = None


@dataclass
class VideoPersonAppearance:
    tmdb_id: int | None
    name: str
    profession: str
    country: str
    imdb_id: str | None
    best_confidence: float
    appearances: int
    timestamps_sec: list[float] = field(default_factory=list)
    profile_url: str | None = None
    local_photo: str | None = None
    top_works: list[dict[str, Any]] = field(default_factory=list)
    matched: bool = True
    closest_name: str | None = None
    face_crop_jpg: bytes | None = None
    total_frames_sampled: int = 0
    total_face_detections: int = 0
    total_clusters: int = 0
    filmography: dict[str, Any] | None = None


def format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


class EntertainmentFaceRecognizer:
    """Fast vectorized 512-D ArcFace matcher with cohort hubness filtering & video clustering."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        threshold: float = 0.40,
        model_name: str = "w600k_r50",
    ):
        self.data_dir = data_dir
        self.threshold = threshold
        self.model_name = model_name
        self._analyzer: FaceEngine | None = None

        self.people_by_id: dict[int, dict[str, Any]] = {}
        self.tmdb_ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self.embeddings: np.ndarray = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.index_backend: str | None = None
        self.last_preview_frame_jpg: bytes | None = None
        self.last_scene_frames_bgr: list[np.ndarray] = []
        self.last_source_title: str = ""
        self.filmography_db = FilmographyDB(self.data_dir / "entertainment.db")
        self.scene_identifier = SceneIdentifier(self.filmography_db)
        self.reload_index()

    @staticmethod
    def _parse_person_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
        if "slno,tmdb_id,imdb_id" in entry:
            ids = entry.get("slno,tmdb_id,imdb_id") or [None, None, None]
            npc = entry.get("name,profession,country") or ["Unknown", "Entertainment", "Unknown"]
            pob_bday = entry.get("place_of_birth,birthday") or [None, None]
            tid = ids[1] if len(ids) > 1 else None
            if tid is None:
                return None
            return {
                "sl_no": ids[0] if len(ids) > 0 else None,
                "tmdb_id": int(tid),
                "imdb_id": ids[2] if len(ids) > 2 else None,
                "name": npc[0] if len(npc) > 0 else "Unknown",
                "profession": npc[1] if len(npc) > 1 else "Entertainment",
                "country": npc[2] if len(npc) > 2 else "Unknown",
                "place_of_birth": pob_bday[0] if len(pob_bday) > 0 else None,
                "birthday": pob_bday[1] if len(pob_bday) > 1 else None,
                "profile_url": entry.get("profile_url"),
            }
        if "tmdb_id" in entry:
            return entry
        return None

    def reload_index(self) -> None:
        people_path = self.data_dir / "people.json"
        index_npz = self.data_dir / "face_index.npz"

        if people_path.exists():
            raw = json.loads(people_path.read_text(encoding="utf-8"))
            self.people_by_id = {}
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                parsed = self._parse_person_entry(entry)
                if parsed is not None:
                    self.people_by_id[int(parsed["tmdb_id"])] = parsed

        index_meta = self.data_dir / "face_index_meta.json"
        if index_meta.exists():
            try:
                meta = json.loads(index_meta.read_text(encoding="utf-8"))
                self.index_backend = meta.get("backend")
            except (json.JSONDecodeError, OSError):
                self.index_backend = None

        if index_npz.exists():
            loaded = np.load(index_npz)
            self.tmdb_ids = loaded["tmdb_ids"].astype(np.int64)
            self.embeddings = loaded["embeddings"].astype(np.float32)
            log.info(
                "Loaded face index: %d people ready for recognition (%s, %d-D).",
                len(self.tmdb_ids),
                self.index_backend or "arcface_r50",
                self.embeddings.shape[1] if self.embeddings.ndim == 2 else 0,
            )
        else:
            log.warning("Face index %s not found yet. Run face_indexer.py first.", index_npz)

    def search_indexed_people(self, query: str, limit: int = 100, exact: bool = False) -> list[dict[str, Any]]:
        """
        Fast search over people indexed inside `face_index.npz` (scales to 500k+ people in <0.2s).
          - exact=True : Exact case-insensitive name match only.
          - exact=False: Normal search (exact + substring + multi-word + typo-tolerant fuzzy match).
        """
        q = re.sub(r"\s+", " ", (query or "").strip().lower())
        if not q or len(self.tmdb_ids) == 0:
            return []

        if not hasattr(self, "_indexed_name_cache") or len(self._indexed_name_cache) != len(self.tmdb_ids):
            cache: list[tuple[int, str, dict[str, Any]]] = []
            exact_map: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for tid_raw in self.tmdb_ids.tolist():
                tid = int(tid_raw)
                p = self.people_by_id.get(tid)
                if not p:
                    continue
                nlow = re.sub(r"\s+", " ", str(p.get("name") or "").strip().lower())
                cache.append((tid, nlow, p))
                exact_map.setdefault(nlow, []).append((tid, p))
            self._indexed_name_cache = cache
            self._indexed_exact_map = exact_map

        def _format_item(tid: int, p: dict[str, Any], score: float) -> dict[str, Any]:
            face_file = self.data_dir / "faces" / f"{tid}.jpg"
            item = dict(p)
            item["local_photo"] = p.get("local_photo") or (str(face_file) if face_file.exists() else "")
            item["search_score"] = round(score, 3)
            return item

        # O(1) instant exact name match
        if exact:
            hits = self._indexed_exact_map.get(q, [])
            return [_format_item(tid, p, 1.0) for tid, p in hits[:limit]]

        q_tokens = q.split()
        q_prefixes = tuple(t[:2] for t in q_tokens if len(t) >= 2)
        scored: list[tuple[float, int, dict[str, Any]]] = []
        fuzzy_candidates: list[tuple[int, str, dict[str, Any]]] = []

        # Fast Pass 1: exact & substring / token substring matches (pure C string ops)
        for tid, name_low, p in self._indexed_name_cache:
            if q == name_low:
                scored.append((1.0, tid, p))
            elif q in name_low:
                scored.append((0.92 if name_low.startswith(q) else 0.88, tid, p))
            elif all(qt in name_low for qt in q_tokens):
                scored.append((0.84, tid, p))
            elif len(q_tokens) > 1 and any(len(qt) >= 3 and qt in name_low for qt in q_tokens):
                fuzzy_candidates.append((tid, name_low, p))
            elif q_prefixes and any(pref in name_low for pref in q_prefixes):
                # Only keep length-compatible fuzzy candidates for typo tolerance
                if abs(len(name_low) - len(q)) <= max(6, len(q) // 2):
                    fuzzy_candidates.append((tid, name_low, p))

        # Pass 2: fuzzy scoring only on shortlisted candidates (handles typos like 'arnold schwarzneger')
        if len(scored) < limit and fuzzy_candidates:
            for tid, name_low, p in fuzzy_candidates[:15000]:
                name_tokens = name_low.split()
                matched_tokens = 0
                token_sim_sum = 0.0
                for qt in q_tokens:
                    best_t = 0.0
                    for nt in name_tokens:
                        if qt == nt:
                            best_t = 1.0
                            break
                        if (len(qt) >= 3 and qt in nt) or (len(nt) >= 3 and nt in qt):
                            best_t = max(best_t, 0.85)
                        elif len(qt) >= 3 and len(nt) >= 3:
                            ratio = difflib.SequenceMatcher(None, qt, nt).ratio()
                            if ratio > best_t:
                                best_t = ratio
                    if best_t >= 0.78:
                        matched_tokens += 1
                    token_sim_sum += best_t

                score = 0.0
                if matched_tokens == len(q_tokens):
                    score = 0.75 + 0.20 * (token_sim_sum / len(q_tokens))
                elif matched_tokens > 0 and len(q_tokens) > 1:
                    score = 0.50 + 0.22 * (token_sim_sum / len(q_tokens))
                else:
                    full_ratio = difflib.SequenceMatcher(None, q, name_low).ratio()
                    if full_ratio >= 0.75:
                        score = full_ratio * 0.80

                if score >= 0.50:
                    scored.append((score, tid, p))

        scored.sort(key=lambda x: (-x[0], str(x[2].get("name") or "")))
        return [_format_item(tid, p, s) for s, tid, p in scored[:limit]]

    def _ensure_analyzer(self) -> FaceEngine:
        if self._analyzer is None:
            self._analyzer = FaceEngine(models_dir=self.data_dir / "models")
            self._analyzer.ensure_loaded()
        return self._analyzer

    def match_embedding(
        self,
        normed_emb: np.ndarray,
        min_cohort_lift: float = MIN_COHORT_LIFT,
    ) -> tuple[int | None, float]:
        tid, score, _closest_tid = self.match_embedding_detailed(normed_emb, min_cohort_lift=min_cohort_lift)
        return tid, score

    def match_embedding_detailed(
        self,
        normed_emb: np.ndarray,
        min_cohort_lift: float = MIN_COHORT_LIFT,
    ) -> tuple[int | None, float, int | None]:
        """
        Vectorized top-K cosine similarity with cohort hubness collapse rejection
        and distinct-person margin verification.
        Returns (matched_tmdb_id_or_None, top1_similarity, closest_tmdb_id_or_None).
        """
        if len(self.embeddings) == 0:
            return None, 0.0, None
        emb = _l2_normalize(normed_emb)
        if self.embeddings.ndim != 2 or self.embeddings.shape[1] != emb.shape[0]:
            return None, 0.0, None

        sims = self.embeddings @ emb
        k_probe = min(len(sims), 15)
        if k_probe < len(sims):
            part_idx = np.argpartition(sims, -k_probe)[-k_probe:]
        else:
            part_idx = np.arange(len(sims))
        sorted_idx = part_idx[np.argsort(sims[part_idx])[::-1]]

        top1_idx = int(sorted_idx[0])
        top1_tid = int(self.tmdb_ids[top1_idx])
        top1_s = float(sims[top1_idx])
        top2_s = float(sims[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        bg_slice = sims[sorted_idx[1 : min(11, len(sorted_idx))]]
        bg10 = float(np.mean(bg_slice)) if len(bg_slice) > 0 else 0.0

        margin = top1_s - top2_s
        lift = top1_s - bg10

        # Reject non-face / misaligned hubness collapse
        if len(bg_slice) >= 5 and bg10 >= MAX_HUBNESS_BG10:
            return None, 0.0, None

        # Standard threshold or strong-margin rescue near threshold
        passes_sim = top1_s >= self.threshold or (
            top1_s >= HARD_MIN_SIM and margin >= STRONG_MARGIN and lift >= min_cohort_lift + 0.04
        )
        passes_margin = len(sorted_idx) < 2 or margin >= MIN_DISTINCT_MARGIN or top1_s >= 0.65
        passes_lift = len(bg_slice) < 3 or lift >= min_cohort_lift

        if passes_sim and passes_margin and passes_lift:
            return top1_tid, top1_s, top1_tid
        return None, top1_s, top1_tid

    def _build_face_match(
        self,
        tid: int | None,
        score: float,
        bbox: tuple[int, int, int, int],
        closest_tid: int | None = None,
        face_crop_jpg: bytes | None = None,
    ) -> FaceMatch:
        if tid is not None and tid in self.people_by_id:
            p = self.people_by_id[tid]
            face_file = self.data_dir / "faces" / f"{tid}.jpg"
            local_photo = p.get("local_photo") or (str(face_file) if face_file.exists() else None)
            return FaceMatch(
                tmdb_id=tid,
                name=p.get("name", "Unknown"),
                profession=p.get("profession", "Entertainment"),
                country=p.get("country", "Unknown"),
                imdb_id=p.get("imdb_id"),
                confidence=round(score * 100.0, 1),
                bbox=bbox,
                profile_url=p.get("profile_url"),
                local_photo=local_photo,
                top_works=p.get("top_works", []),
                face_crop_jpg=face_crop_jpg,
                filmography=self.filmography_db.get_person_filmography(tid),
            )
        closest_name = (
            self.people_by_id[closest_tid].get("name")
            if closest_tid is not None and closest_tid in self.people_by_id
            else None
        )
        return FaceMatch(
            tmdb_id=None,
            name="Unknown Person",
            profession="N/A",
            country="N/A",
            imdb_id=None,
            confidence=round(max(0.0, score) * 100.0, 1),
            bbox=bbox,
            closest_name=closest_name,
            face_crop_jpg=face_crop_jpg,
        )

    def recognize_frame(self, bgr_image: np.ndarray, use_flip_tta: bool = True) -> list[FaceMatch]:
        analyzer = self._ensure_analyzer()
        faces = analyzer.get(bgr_image, use_flip_tta=use_flip_tta)
        matches: list[FaceMatch] = []
        for face in faces:
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            tid, score, closest_tid = self.match_embedding_detailed(face.normed_embedding)
            crop = self._crop_face_jpg(bgr_image, face.bbox)
            matches.append(self._build_face_match(tid, score, (x1, y1, x2, y2), closest_tid=closest_tid, face_crop_jpg=crop))
        matches.sort(key=lambda m: (m.tmdb_id is not None, m.confidence), reverse=True)
        return matches

    @staticmethod
    def annotate_image(bgr_image: np.ndarray, matches: list[FaceMatch]) -> np.ndarray:
        canvas = bgr_image.copy()
        for m in matches:
            x1, y1, x2, y2 = m.bbox
            color = (46, 204, 113) if m.tmdb_id is not None else (180, 180, 180)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{m.name} ({m.profession}) {m.confidence:.0f}%" if m.tmdb_id else "Unknown"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_top = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + 10), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, y_top + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )
        return canvas

    def recognize_image_url(self, image_url: str) -> tuple[np.ndarray, list[FaceMatch]]:
        headers = {
            "User-Agent": UA,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
        resp = requests.get(image_url, headers=headers, timeout=30)
        resp.raise_for_status()
        if not resp.content:
            raise ValueError(f"Empty image response from URL: {image_url}")
        buf = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image from URL: {image_url}")
        self.last_scene_frames_bgr = [img]
        self.last_source_title = image_url
        matches = self.recognize_frame(img, use_flip_tta=True)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

    def recognize_image_file(self, image_path: Path | str) -> tuple[np.ndarray, list[FaceMatch]]:
        raw_str = str(image_path).strip()
        if raw_str.lower().startswith(("http://", "https://")):
            return self.recognize_image_url(raw_str)
        img = cv2.imdecode(np.fromfile(raw_str, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        self.last_scene_frames_bgr = [img]
        self.last_source_title = Path(raw_str).name
        matches = self.recognize_frame(img, use_flip_tta=True)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

    @staticmethod
    def _crop_face_jpg(bgr_image: np.ndarray, bbox: np.ndarray) -> bytes | None:
        h_img, w_img = bgr_image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(bw * 0.25), int(bh * 0.25)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w_img, x2 + pad_x)
        cy2 = min(h_img, y2 + pad_y)
        if cx2 - cx1 < 12 or cy2 - cy1 < 12:
            return None
        crop = bgr_image[cy1:cy2, cx1:cx2]
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return buf.tobytes() if ok else None

    def _cluster_and_match_video_faces(
        self,
        observations: list[tuple[int, float, np.ndarray, float, bytes | None]],
        total_frames_sampled: int = 0,
        include_unknown: bool = True,
    ) -> list[VideoPersonAppearance]:
        """
        Clusters ALL detected video faces across frames (sim >= 0.42, never merging two faces
        from the same frame) and identifies each character via quality-weighted 512-D
        ArcFace centroids with per-frame fallback. Returns BOTH matched people and
        unmatched characters (with their cropped face from the video).
        """
        clusters: list[dict[str, Any]] = []
        for frame_idx, ts, emb, quality, crop_jpg in observations:
            best_cl = None
            best_sim = 0.42
            for cl in clusters:
                if frame_idx in cl["frames"]:
                    continue
                sim = float(np.dot(cl["centroid"], emb))
                if sim >= best_sim:
                    best_sim = sim
                    best_cl = cl
            if best_cl is not None:
                best_cl["embs"].append(emb)
                best_cl["weights"].append(max(0.1, quality))
                best_cl["frames"].add(frame_idx)
                best_cl["timestamps"].append(ts)
                if crop_jpg is not None and quality > best_cl["best_quality"]:
                    best_cl["best_quality"] = quality
                    best_cl["best_crop"] = crop_jpg
                w = np.array(best_cl["weights"], dtype=np.float32)[:, None]
                best_cl["centroid"] = _l2_normalize(np.sum(np.stack(best_cl["embs"]) * w, axis=0))
            else:
                clusters.append({
                    "embs": [emb],
                    "weights": [max(0.1, quality)],
                    "frames": {frame_idx},
                    "timestamps": [ts],
                    "centroid": emb.copy(),
                    "best_quality": quality,
                    "best_crop": crop_jpg,
                })

        total_clusters = len(clusters)
        total_detections = len(observations)
        log.info(
            "Video analysis: %d frames sampled | %d face detections grouped into %d distinct character cluster(s).",
            total_frames_sampled,
            total_detections,
            total_clusters,
        )
        if not clusters:
            return []

        base_threshold = max(HARD_MIN_SIM, float(self.threshold))
        found: dict[int, VideoPersonAppearance] = {}
        unknown_list: list[VideoPersonAppearance] = []

        for cl in sorted(clusters, key=lambda c: (len(c["frames"]), c["best_quality"]), reverse=True):
            cl_count = len(cl["frames"])
            # Match strictly using the top-3 straightest, cleanest HD frontal faces in this cluster
            # (squared quality weights so the crispest straight-on HD face dominates)
            ranked_obs = sorted(zip(cl["weights"], cl["embs"]), key=lambda x: x[0], reverse=True)[:3]
            top_w = np.array([w * w for w, _ in ranked_obs], dtype=np.float32)[:, None]
            top_embs = np.stack([e for _, e in ranked_obs], axis=0)
            clean_centroid = _l2_normalize(np.sum(top_embs * top_w, axis=0))

            eff_thresh = max(HARD_MIN_SIM, base_threshold - 0.03) if cl_count >= 3 else base_threshold
            req_lift = VIDEO_MIN_COHORT_LIFT if cl_count >= 2 else max(0.13, VIDEO_MIN_COHORT_LIFT + 0.02)

            saved_thresh = self.threshold
            self.threshold = eff_thresh
            closest_tid: int | None = None
            try:
                # Try the #1 straightest clean HD face AND the top-3 clean centroid, keeping the best match
                tid, score, closest_tid = self.match_embedding_detailed(clean_centroid, min_cohort_lift=req_lift)
                best_tid, best_score = tid, score
                for _w, emb in ranked_obs:
                    s_tid, s_score, s_closest = self.match_embedding_detailed(emb, min_cohort_lift=req_lift)
                    if s_tid is not None and (best_tid is None or s_score > best_score):
                        best_tid, best_score = s_tid, s_score
                    if closest_tid is None and s_closest is not None:
                        closest_tid = s_closest
                tid, score = best_tid, best_score
            finally:
                self.threshold = saved_thresh

            if tid is None or tid not in self.people_by_id:
                if include_unknown:
                    closest_name = (
                        self.people_by_id[closest_tid].get("name")
                        if closest_tid is not None and closest_tid in self.people_by_id
                        else None
                    )
                    unknown_list.append(
                        VideoPersonAppearance(
                            tmdb_id=None,
                            name=f"Unknown Character #{len(unknown_list) + 1}",
                            profession="Not in DB / Below Min Sim",
                            country="Unknown",
                            imdb_id=None,
                            best_confidence=round(max(0.0, score) * 100.0, 1),
                            appearances=cl_count,
                            timestamps_sec=sorted(cl["timestamps"]),
                            matched=False,
                            closest_name=closest_name,
                            face_crop_jpg=cl["best_crop"],
                            total_frames_sampled=total_frames_sampled,
                            total_face_detections=total_detections,
                            total_clusters=total_clusters,
                        )
                    )
                continue

            peak_score = score
            if len(self.embeddings) > 0:
                idx_matches = np.where(self.tmdb_ids == tid)[0]
                if len(idx_matches) > 0:
                    target_vec = self.embeddings[int(idx_matches[0])]
                    for emb in cl["embs"]:
                        peak_score = max(peak_score, float(np.dot(target_vec, emb)))

            p = self.people_by_id[tid]
            face_file = self.data_dir / "faces" / f"{tid}.jpg"
            local_photo = p.get("local_photo") or (str(face_file) if face_file.exists() else None)
            conf = round(max(score, peak_score) * 100.0, 1)
            prev = found.get(tid)
            if prev is None:
                found[tid] = VideoPersonAppearance(
                    tmdb_id=tid,
                    name=p.get("name", "Unknown"),
                    profession=p.get("profession", "Entertainment"),
                    country=p.get("country", "Unknown"),
                    imdb_id=p.get("imdb_id"),
                    best_confidence=conf,
                    appearances=cl_count,
                    timestamps_sec=sorted(cl["timestamps"]),
                    profile_url=p.get("profile_url"),
                    local_photo=local_photo,
                    top_works=p.get("top_works", []),
                    matched=True,
                    face_crop_jpg=cl["best_crop"],
                    total_frames_sampled=total_frames_sampled,
                    total_face_detections=total_detections,
                    total_clusters=total_clusters,
                    filmography=self.filmography_db.get_person_filmography(tid),
                )
            else:
                prev.appearances += cl_count
                prev.best_confidence = max(prev.best_confidence, conf)
                prev.timestamps_sec = sorted(prev.timestamps_sec + cl["timestamps"])

        matched_sorted = sorted(found.values(), key=lambda x: (x.appearances, x.best_confidence), reverse=True)
        log.info(
            "Video results: %d matched in DB, %d unmatched character(s) (total %d characters).",
            len(matched_sorted),
            len(unknown_list),
            len(matched_sorted) + len(unknown_list),
        )
        return matched_sorted + unknown_list

    @staticmethod
    def _frame_clarity_score(bgr: np.ndarray) -> float:
        """Scores frame cleanliness (returns 0 for black/fade frames, higher for crisp sharp HD frames)."""
        if bgr is None or bgr.size == 0:
            return 0.0
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        if mean_luma < 14.0 or mean_luma > 246.0:
            return 0.0
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _update_best_preview(self, frame: np.ndarray, clarity: float, best_clarity: float) -> float:
        if clarity > best_clarity and frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                self.last_preview_frame_jpg = buf.tobytes()
                return clarity
        return best_clarity

    def recognize_video_file(
        self,
        video_path: Path | str,
        sample_interval_sec: float = 2.0,
        num_frames: int | None = None,
        full_scan: bool = False,
        max_minutes: float = 0.0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        include_unknown: bool = True,
    ) -> list[VideoPersonAppearance]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_minutes and max_minutes > 0.0:
            limit_frames = max(1, int(round(max_minutes * 60.0 * fps)))
            effective_total = min(total_frames, limit_frames) if total_frames > 0 else limit_frames
            log.info(
                "Limiting video processing to first %.1f minute(s) (%d/%d frames).",
                max_minutes,
                effective_total,
                total_frames,
            )
        else:
            effective_total = total_frames

        frames: list[tuple[float, np.ndarray]] = []
        self.last_preview_frame_jpg = None
        best_preview_clarity = -1.0

        try:
            if not full_scan and num_frames is not None and num_frames > 0 and effective_total > 0:
                if num_frames == 1:
                    positions = [0]
                else:
                    positions = sorted({
                        min(effective_total - 1, int(round(i * (effective_total - 1) / (num_frames - 1))))
                        for i in range(num_frames)
                    })
                log.info("Sampling %d clean HD frames from 0s to %s...", len(positions), format_timestamp(effective_total / fps))
                for idx, pos in enumerate(positions, start=1):
                    if cancel_check and cancel_check():
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                    best_frame = None
                    best_score = -1.0
                    for _offset in range(3):
                        ret, cand = cap.read()
                        if not ret or cand is None:
                            break
                        sc = self._frame_clarity_score(cand)
                        if sc > best_score:
                            best_score = sc
                            best_frame = cand
                        for _ in range(3):
                            if not cap.grab():
                                break
                    if best_frame is None or best_score <= 0.0:
                        continue
                    best_preview_clarity = self._update_best_preview(best_frame, best_score, best_preview_clarity)
                    frames.append((pos / fps, best_frame))
                    if progress_cb:
                        progress_cb(idx, len(positions) * 2)
            else:
                step = max(1, int(round(fps * sample_interval_sec)))
                log.info(
                    "Scanning video 0s -> %s (every %.1fs, %d frames)...",
                    format_timestamp(effective_total / fps) if effective_total > 0 else "end",
                    sample_interval_sec,
                    effective_total,
                )
                frame_idx = 0
                while True:
                    if cancel_check and cancel_check():
                        break
                    if effective_total > 0 and frame_idx >= effective_total:
                        break
                    if frame_idx % step == 0 or (effective_total > 0 and frame_idx == effective_total - 1):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        sc = self._frame_clarity_score(frame)
                        if sc > 0.0:
                            best_preview_clarity = self._update_best_preview(frame, sc, best_preview_clarity)
                            frames.append((frame_idx / fps, frame))
                        if progress_cb and effective_total > 0:
                            progress_cb(min(frame_idx, effective_total), effective_total * 2)
                    else:
                        if not cap.grab():
                            break
                    frame_idx += 1
        finally:
            cap.release()

        log.info("Extracted %d clean HD frames from video.", len(frames))
        return self._analyze_frames_batched(
            frames,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            include_unknown=include_unknown,
            progress_offset_half=True,
        )

    def _sample_hls_frames(
        self,
        m3u8_url: str,
        num_frames: int = 60,
        full_scan: bool = False,
        max_minutes: float = 0.0,
        progress_cb: Callable[[int, int], None] | None = None,
        extra_headers: dict[str, str] | None = None,
        proxy_url: str | None = None,
    ) -> list[tuple[float, np.ndarray]]:
        """Download & decode HD (up to 1080p/4K) HLS (.m3u8) segments in parallel with TCP keep-alive."""
        session = requests.Session()
        session.headers.update({"User-Agent": UA})
        if extra_headers:
            session.headers.update(extra_headers)
        if proxy_url:
            session.proxies.update({"http": proxy_url, "https": proxy_url})
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        session.mount("https://", adapter)
        session.mount("http://", adapter)

        resp = session.get(m3u8_url, timeout=20)
        resp.raise_for_status()
        text = resp.text

        if "#EXT-X-STREAM-INF" in text:
            variants: list[tuple[int, int, str]] = []
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                if ln.startswith("#EXT-X-STREAM-INF") and i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                    res_m = re.search(r"RESOLUTION=\d+x(\d+)", ln)
                    bw_m = re.search(r"BANDWIDTH=(\d+)", ln)
                    height = int(res_m.group(1)) if res_m else 0
                    bw = int(bw_m.group(1)) if bw_m else 0
                    variants.append((height, bw, urllib.parse.urljoin(m3u8_url, lines[i + 1])))
            if variants:
                # Always pick the ABSOLUTE HIGHEST HD resolution & bandwidth (4K / 1080p / highest available)
                chosen_v = max(variants, key=lambda x: (x[0], x[1]))
                log.info(
                    "Selected highest HD HLS stream variant: %s (bandwidth=%d)",
                    f"{chosen_v[0]}p" if chosen_v[0] else "highest",
                    chosen_v[1],
                )
                m3u8_url = chosen_v[2]
                text = session.get(m3u8_url, timeout=20).text

        init_bytes = b""
        is_fmp4 = False
        map_m = re.search(r'#EXT-X-MAP:[^\n]*URI="([^"]+)"', text)
        if map_m:
            is_fmp4 = True
            try:
                init_bytes = session.get(urllib.parse.urljoin(m3u8_url, map_m.group(1)), timeout=15).content
            except requests.RequestException:
                init_bytes = b""

        seg_urls: list[str] = []
        seg_durs: list[float] = []
        last_dur = 4.0
        for ln in text.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#EXTINF:"):
                try:
                    last_dur = float(s.split(":", 1)[1].split(",", 1)[0])
                except ValueError:
                    last_dur = 4.0
            elif not s.startswith("#"):
                seg_urls.append(urllib.parse.urljoin(m3u8_url, s))
                seg_durs.append(last_dur)
        if not seg_urls:
            return []

        if max_minutes and max_minutes > 0.0:
            max_sec = max_minutes * 60.0
            cum = 0.0
            cut = 0
            for d in seg_durs:
                cum += d
                cut += 1
                if cum >= max_sec:
                    break
            seg_urls = seg_urls[: max(1, cut)]
            log.info("Limiting HLS scan to first %.1f minute(s) (%d segments).", max_minutes, len(seg_urls))

        n = len(seg_urls)
        if full_scan or num_frames <= 0 or num_frames >= n:
            chosen_indices = list(range(n))
        elif num_frames == 1:
            chosen_indices = [0]
        else:
            chosen_indices = sorted({
                min(n - 1, int(round(i * (n - 1) / (num_frames - 1))))
                for i in range(num_frames)
            })
        chosen = [(idx, seg_urls[idx]) for idx in chosen_indices]
        seg_ext = ".mp4" if is_fmp4 else ".ts"
        keep_k = 2 if full_scan else 3

        self.last_preview_frame_jpg = None
        best_preview_clarity = -1.0
        frames: list[tuple[float, np.ndarray]] = []
        total_segs = len(chosen)

        with tempfile.TemporaryDirectory(prefix="entface_hls_") as tmpdir:
            def _fetch_and_decode(item: tuple[int, str]) -> list[tuple[float, float, np.ndarray]]:
                idx, u = item
                try:
                    r = session.get(u, timeout=20)
                    if r.status_code != 200 or not r.content:
                        return []
                    seg_path = os.path.join(tmpdir, f"seg_{idx}{seg_ext}")
                    with open(seg_path, "wb") as fh:
                        if init_bytes:
                            fh.write(init_bytes)
                        fh.write(r.content)
                    cap = cv2.VideoCapture(seg_path)
                    seg_candidates: list[tuple[float, float, np.ndarray]] = []
                    if cap.isOpened():
                        step_idx = 0
                        while step_idx < 6:
                            ok, fr = cap.read()
                            if not ok or fr is None:
                                break
                            clarity = self._frame_clarity_score(fr)
                            if clarity > 0.0:
                                seg_candidates.append((clarity, float(idx * 4 + step_idx * 0.7), fr))
                            step_idx += 1
                            for _ in range(14):
                                if not cap.grab():
                                    step_idx = 99
                                    break
                        cap.release()
                    try:
                        os.remove(seg_path)
                    except OSError:
                        pass
                    seg_candidates.sort(key=lambda x: x[0], reverse=True)
                    return seg_candidates[:keep_k]
                except Exception:
                    return []

            with ThreadPoolExecutor(max_workers=20) as pool:
                for done_i, seg_top in enumerate(pool.map(_fetch_and_decode, chosen), start=1):
                    for clarity, ts, fr in seg_top:
                        best_preview_clarity = self._update_best_preview(fr, clarity, best_preview_clarity)
                        frames.append((ts, fr))
                    if progress_cb and total_segs > 0:
                        progress_cb(done_i, total_segs * 2)

        log.info(
            "Extracted %d clean HD frames from %d/%d HLS segments (0s -> end).",
            len(frames),
            len(chosen),
            n,
        )
        return frames

    def _analyze_frames_batched(
        self,
        frames: list[tuple[float, np.ndarray]],
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        include_unknown: bool = True,
        progress_offset_half: bool = True,
    ) -> list[VideoPersonAppearance]:
        """
        Two-stage super-fast video face analyzer:
          Stage 1: RetinaFace extracts ALL straight clean HD frontal face crops across all frames.
          Stage 2: ONE batched 512-D ArcFace ONNX pass (batch_size=32 + flip TTA) embeds them all at once.
        """
        analyzer = self._ensure_analyzer()
        total_fr = len(frames)
        self.last_scene_frames_bgr = []
        if frames:
            step = max(1, total_fr // 6)
            for _ts, _fr in frames[::step][:6]:
                if _fr is not None and _fr.size > 0:
                    h0, w0 = _fr.shape[:2]
                    if w0 > 640:
                        scale = 640.0 / w0
                        _fr = cv2.resize(_fr, (640, max(1, int(h0 * scale))), interpolation=cv2.INTER_AREA)
                    self.last_scene_frames_bgr.append(_fr)
        pending_crops: list[np.ndarray] = []
        pending_meta: list[tuple[int, float, float, bytes | None]] = []

        for idx, (ts, frame) in enumerate(frames, start=1):
            if cancel_check and cancel_check():
                break
            detected = analyzer.detect_straight_faces_no_embed(
                frame, min_face_size=40, min_sharpness=30.0, min_frontal=0.56, max_faces=10
            )
            for aligned, bbox, _det_s, _sharp, _front, qual in detected:
                crop = self._crop_face_jpg(frame, bbox)
                pending_crops.append(aligned)
                pending_meta.append((idx, ts, qual, crop))
            if progress_cb and total_fr > 0:
                if progress_offset_half:
                    progress_cb(total_fr + idx, total_fr * 2)
                else:
                    progress_cb(idx, total_fr)

        # Soft fallback only if zero strict frontal HD faces were found across all frames
        if not pending_crops and frames:
            log.info("No strict frontal HD faces found; retrying with relaxed frontal filter...")
            for idx, (ts, frame) in enumerate(frames, start=1):
                if cancel_check and cancel_check():
                    break
                detected = analyzer.detect_straight_faces_no_embed(
                    frame, min_face_size=28, min_sharpness=16.0, min_frontal=0.38, max_faces=10
                )
                for aligned, bbox, _det_s, _sharp, _front, qual in detected:
                    crop = self._crop_face_jpg(frame, bbox)
                    pending_crops.append(aligned)
                    pending_meta.append((idx, ts, qual, crop))

        observations: list[tuple[int, float, np.ndarray, float, bytes | None]] = []
        if pending_crops:
            log.info("Batch-embedding %d straight clean HD faces with 512-D ArcFace...", len(pending_crops))
            embs = analyzer.embed_aligned_batch(pending_crops, use_flip_tta=True, batch_size=32)
            for (idx, ts, qual, crop), emb in zip(pending_meta, embs):
                observations.append((idx, ts, emb, qual, crop))

        return self._cluster_and_match_video_faces(
            observations,
            total_frames_sampled=total_fr,
            include_unknown=include_unknown,
        )

    @staticmethod
    def _extract_gdrive_file_id(url: str) -> str | None:
        if "drive.google.com" not in url.lower() and "drive.usercontent.google.com" not in url.lower():
            return None
        for pat in (r"/file/d/([a-zA-Z0-9_-]{15,})", r"[?&]id=([a-zA-Z0-9_-]{15,})"):
            m = re.search(pat, url)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _download_gdrive_video(
        file_id: str,
        dest: Path,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Downloads a public Google Drive video directly (handles large-file confirm=t bypass)."""
        dl_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        log.info("Downloading public Google Drive video (id=%s) using direct IP...", file_id)
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})
        resp = sess.get(dl_url, stream=True, timeout=(15, 120), allow_redirects=True)
        resp.raise_for_status()

        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            html_head = resp.text[:4000]
            m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html_head)
            if m_uuid:
                dl_url2 = f"{dl_url}&uuid={m_uuid.group(1)}"
                resp = sess.get(dl_url2, stream=True, timeout=(15, 120), allow_redirects=True)
                resp.raise_for_status()
            else:
                raise RuntimeError("Google Drive link returned HTML instead of video (ensure sharing is set to 'Anyone with the link').")

        total_bytes = int(resp.headers.get("Content-Length") or 0)
        cd_hdr = resp.headers.get("Content-Disposition") or ""
        m_cd = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd_hdr, re.IGNORECASE)
        gdrive_fname = m_cd.group(1).strip() if m_cd else ""
        written = 0
        last_pct = -1
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if total_bytes > 0:
                    pct = int(written * 100 / total_bytes)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        log.info("  Google Drive download: %d%% (%.1f / %.1f MB)", pct, written / 1048576, total_bytes / 1048576)
                    if progress_cb:
                        progress_cb(min(written, total_bytes), total_bytes * 4)
        if written == 0:
            raise RuntimeError("Google Drive download produced an empty file.")
        log.info("Downloaded Google Drive video: %.1f MB%s", written / 1048576, f" ({gdrive_fname})" if gdrive_fname else "")
        if gdrive_fname:
            named_dest = dest.parent / re.sub(r'[<>:"/\\|?*]+', "_", gdrive_fname)
            try:
                dest.replace(named_dest)
                return named_dest
            except OSError:
                pass
        return dest

    def recognize_online_video(
        self,
        url: str,
        sample_interval_sec: float = 2.0,
        num_frames: int = 60,
        full_scan: bool = False,
        max_minutes: float = 0.0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        include_unknown: bool = True,
    ) -> list[VideoPersonAppearance]:
        """
        Analyzes an online video in highest HD.
        Supports:
          - Public Google Drive video links (direct IP download!)
          - Hoster Embed URLs (direct IP first, residential proxy fallback)
          - Direct HLS (.m3u8) streams
          - YouTube / Vimeo / social URLs via yt-dlp
          - Direct MP4 URLs
        """
        # 1) Public Google Drive video link (direct IP)
        gdrive_id = self._extract_gdrive_file_id(url)
        if gdrive_id:
            with tempfile.TemporaryDirectory(prefix="entface_gdrive_") as tmp_dir:
                vid_path = self._download_gdrive_video(gdrive_id, Path(tmp_dir) / "gdrive_video.mp4", progress_cb=progress_cb)
                self.last_source_title = vid_path.name
                return self.recognize_video_file(
                    vid_path,
                    sample_interval_sec=sample_interval_sec,
                    num_frames=num_frames,
                    full_scan=full_scan,
                    max_minutes=max_minutes,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                    include_unknown=include_unknown,
                )

        stream_url = url
        stream_headers: dict[str, str] = {"User-Agent": UA}
        stream_proxy: str | None = None

        low = url.lower()
        is_direct_media = (".m3u8" in low) or urlparse_path_endswith(low, (".mp4", ".mkv", ".webm", ".mov", ".avi"))
        is_yt_like = any(h in low for h in ("youtube.com", "youtu.be", "vimeo.com", "tiktok.com", "twitch.tv"))
        if not is_direct_media and not is_yt_like:
            log.info("Resolving embed URL (direct IP first, residential proxy fallback): %s", url)
            resolved = resolve_embed_stream(url)
            if resolved:
                stream_url = resolved["stream_url"]
                stream_headers.update(resolved.get("headers") or {})
                stream_proxy = resolved.get("proxy_url")

        if ".m3u8" in stream_url.lower():
            log.info(
                "Scanning HD HLS (.m3u8) stream (%s): %s",
                f"FIRST {max_minutes:.1f} MIN" if max_minutes > 0 else ("FULL VIDEO 0s->end" if full_scan else f"{num_frames} segments 0s->end"),
                stream_url,
            )
            frames: list[tuple[float, np.ndarray]] = []
            try:
                frames = self._sample_hls_frames(
                    stream_url,
                    num_frames=num_frames,
                    full_scan=full_scan,
                    max_minutes=max_minutes,
                    progress_cb=progress_cb,
                    extra_headers=stream_headers,
                    proxy_url=stream_proxy,
                )
            except Exception as exc:
                log.warning("Direct HLS sampling failed (%s); falling back to yt-dlp...", exc)

            if frames:
                return self._analyze_frames_batched(
                    frames,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                    include_unknown=include_unknown,
                    progress_offset_half=True,
                )

        with tempfile.TemporaryDirectory(prefix="entface_vid_") as tmp_dir:
            out_template = str(Path(tmp_dir) / "video.%(ext)s")
            cmd = [
                "yt-dlp",
                "-f",
                "bestvideo[ext=mp4]/best[ext=mp4]/best",
                "--no-playlist",
                "--js-runtimes",
                "node",
                "--extractor-args",
                "youtube:player_client=android,web",
                "-o",
                out_template,
            ]
            # Support optional cookies.txt (or YOUTUBE_COOKIES env var) for authenticated YouTube downloads
            cookies_file = self.data_dir / "cookies.txt"
            env_cookies = os.getenv("YOUTUBE_COOKIES", "").strip()
            if env_cookies and not cookies_file.exists():
                tmp_cookies = Path(tmp_dir) / "cookies.txt"
                tmp_cookies.write_text(env_cookies, encoding="utf-8")
                cookies_file = tmp_cookies
            if cookies_file.exists() and cookies_file.stat().st_size > 0:
                cmd += ["--cookies", str(cookies_file)]

            if stream_headers.get("Referer"):
                cmd += ["--referer", stream_headers["Referer"]]
            if stream_headers.get("User-Agent"):
                cmd += ["--user-agent", stream_headers["User-Agent"]]
            if stream_proxy:
                cmd += ["--proxy", stream_proxy]
            cmd.append(stream_url)
            log.info("Downloading online video via yt-dlp: %s", stream_url)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            files = list(Path(tmp_dir).glob("video.*")) if proc.returncode == 0 else []

            if not files:
                try:
                    proxies = {"http": stream_proxy, "https": stream_proxy} if stream_proxy else None
                    resp = requests.get(stream_url, headers=stream_headers, proxies=proxies, stream=True, timeout=60)
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if resp.status_code == 200 and ("video" in ctype or "octet-stream" in ctype):
                        direct_path = Path(tmp_dir) / "video.mp4"
                        with direct_path.open("wb") as fh:
                            for chunk in resp.iter_content(chunk_size=1024 * 256):
                                if chunk:
                                    fh.write(chunk)
                        if direct_path.stat().st_size > 0:
                            files = [direct_path]
                except requests.RequestException:
                    pass

            if not files:
                err_msg = proc.stderr.strip() or proc.stdout.strip() or "Could not download video."
                raise RuntimeError(f"Online video download failed: {err_msg}")
            return self.recognize_video_file(
                files[0],
                sample_interval_sec=sample_interval_sec,
                num_frames=num_frames,
                full_scan=full_scan,
                max_minutes=max_minutes,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                include_unknown=include_unknown,
            )


def urlparse_path_endswith(url_low: str, exts: tuple[str, ...]) -> bool:
    return urllib.parse.urlparse(url_low).path.endswith(exts)


def _is_video_source(target: str) -> bool:
    low = target.lower().strip()
    if any(tok in low for tok in (".m3u8", ".mpd", "drive.google.com", "drive.usercontent.google.com", "/hls/", "/hls2/", "/e/", "/embed/", "/v/", "/stream/", "/live/")):
        return True
    if low.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(low)
        if parsed.path.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".avif")):
            return False
        video_hosts = (
            "youtube.com", "youtu.be", "vimeo.com", "tiktok.com", "dailymotion.com",
            "twitch.tv", "voe.sx", "dood", "streamtape", "filemoon", "mixdrop", "vidhide", "luluvdo",
        )
        if any(h in parsed.netloc for h in video_hosts):
            return True
        if parsed.path.endswith((".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv", ".m4v", ".ts", ".m3u8")):
            return True
        # Non-image web pages with embed-like URLs default to video/embed resolution
        return not bool(re.search(r"\.[a-z0-9]{2,5}$", parsed.path))
    return low.endswith((".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv", ".m4v", ".ts", ".m3u8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identify human characters from any image URL, local image, MP4, YouTube, or HLS (.m3u8) stream."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data folder containing face_index.npz & people.json.")
    parser.add_argument("--threshold", type=float, default=0.40, help="Cosine similarity threshold (default: 0.40).")
    parser.add_argument("--source", type=str, default=None, help="Auto-detect any image/video path or URL (.m3u8, YouTube, MP4, web image).")
    parser.add_argument("--image", type=str, default=None, help="Path or online URL (http/https) to an image/screenshot.")
    parser.add_argument("--video", type=Path, default=None, help="Path to an offline local video.")
    parser.add_argument("--url", type=str, default=None, help="Online video URL (YouTube, Vimeo, HLS .m3u8, direct MP4).")
    parser.add_argument("--frames", type=int, default=60, help="Segments/frames to sample if --full-scan is not set (default: 60).")
    parser.add_argument("--full-scan", action="store_true", help="Scan FULL video from first second (0s) to last second (end).")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Process only the first N minutes of the video (0 = full length).")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between frames in local --full-scan mode (default: 2.0).")
    parser.add_argument("--require-index", action="store_true", help="Fail immediately if face_index.npz is missing or empty.")
    parser.add_argument("--identify-scene", action="store_true", help="Enable non-AI Movie/TV Show Scene Identification (default: OFF).")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional output folder to save extracted HD straight human faces + results.json.")
    args = parser.parse_args()

    rec = EntertainmentFaceRecognizer(data_dir=args.data_dir, threshold=args.threshold)
    if args.require_index and len(rec.tmdb_ids) == 0:
        raise RuntimeError(f"face_index.npz is missing or empty in {args.data_dir.resolve()} — cannot match against database!")

    last_bar_pct = [-1]

    def _cli_progress(cur: int, tot: int) -> None:
        if tot <= 0:
            return
        pct = min(100, int(round(cur * 100 / tot)))
        if pct >= last_bar_pct[0] + 5 or pct == 100:
            last_bar_pct[0] = pct
            filled = int(pct / 5)
            bar = "#" * filled + "-" * (20 - filled)
            print(f"[{bar}] {pct:3d}% ({cur}/{tot})", flush=True)

    image_target = args.image
    video_target = args.video
    url_target = args.url

    if args.source:
        src = args.source.strip()
        if _is_video_source(src):
            if src.lower().startswith(("http://", "https://")):
                url_target = src
            else:
                video_target = Path(src)
        else:
            image_target = src

    report: list[dict[str, Any]] = []
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "faces").mkdir(parents=True, exist_ok=True)

    if image_target:
        annotated, matches = rec.recognize_image_file(image_target)
        if not matches:
            print("No human faces detected in this image.")
        if args.save_dir:
            cv2.imwrite(str(args.save_dir / "annotated.jpg"), annotated)
        for i, m in enumerate(matches, start=1):
            db_img = m.local_photo or m.profile_url or "N/A"
            print(
                f"[{i}] {m.name} | {m.profession} | {m.country} | {m.confidence:.1f}% | "
                f"TMDB: {m.tmdb_id} | IMDb: {m.imdb_id} | DB Photo: {db_img}"
            )
            face_file = None
            if args.save_dir and m.face_crop_jpg:
                safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", m.name)[:40]
                fp = args.save_dir / "faces" / f"{i:03d}_{safe}.jpg"
                fp.write_bytes(m.face_crop_jpg)
                face_file = str(fp.name)
            report.append({
                "rank": i,
                "matched": m.tmdb_id is not None,
                "name": m.name,
                "profession": m.profession,
                "country": m.country,
                "confidence_pct": m.confidence,
                "tmdb_id": m.tmdb_id,
                "imdb_id": m.imdb_id,
                "closest_name": m.closest_name,
                "db_photo": db_img,
                "extracted_face": face_file,
                "filmography": m.filmography,
            })
    elif video_target or url_target:
        if url_target:
            people = rec.recognize_online_video(
                url_target,
                sample_interval_sec=args.interval,
                num_frames=args.frames,
                full_scan=args.full_scan,
                max_minutes=max(0.0, args.max_minutes),
                progress_cb=_cli_progress,
                include_unknown=True,
            )
        else:
            assert video_target is not None
            people = rec.recognize_video_file(
                video_target,
                sample_interval_sec=args.interval,
                num_frames=None if args.full_scan else args.frames,
                full_scan=args.full_scan,
                max_minutes=max(0.0, args.max_minutes),
                progress_cb=_cli_progress,
                include_unknown=True,
            )
        if not people:
            print("No straight front-facing human characters detected in this video.")
        for i, p in enumerate(people, start=1):
            ts_str = ", ".join(format_timestamp(t) for t in p.timestamps_sec[:6])
            db_img = p.local_photo or p.profile_url or "N/A"
            status = "MATCH" if p.matched else f"UNMATCHED (closest: {p.closest_name or 'N/A'})"
            print(
                f"[{i}] [{status}] {p.name} ({p.profession}, {p.country}) | {p.best_confidence:.1f}% | "
                f"Frames: {p.appearances} | At: {ts_str} | DB Photo: {db_img}"
            )
            face_file = None
            if args.save_dir and p.face_crop_jpg:
                safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", p.name)[:40]
                fp = args.save_dir / "faces" / f"{i:03d}_{safe}.jpg"
                fp.write_bytes(p.face_crop_jpg)
                face_file = str(fp.name)
            report.append({
                "rank": i,
                "matched": p.matched,
                "name": p.name,
                "profession": p.profession,
                "country": p.country,
                "confidence_pct": p.best_confidence,
                "appearances": p.appearances,
                "timestamps": [format_timestamp(t) for t in p.timestamps_sec[:10]],
                "tmdb_id": p.tmdb_id,
                "imdb_id": p.imdb_id,
                "closest_name": p.closest_name,
                "db_photo": db_img,
                "extracted_face": face_file,
                "filmography": p.filmography,
            })
    else:
        parser.print_help()
        return

    if args.save_dir:
        out_json = args.save_dir / "results.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        # Non-AI Movie / TV Show Scene Identification (default OFF unless --identify-scene is set)
        matched_rows = [r for r in report if r.get("matched") and r.get("tmdb_id") is not None]
        src_label = str(url_target or video_target or image_target or "")
        likely_titles: list[dict[str, Any]] = []
        if args.identify_scene:
            likely_titles = rec.scene_identifier.identify_scene(
                matched_people=matched_rows,
                scene_frames_bgr=rec.last_scene_frames_bgr,
                source_hint=rec.last_source_title or src_label,
                source_url=str(url_target or (image_target if str(image_target or "").startswith("http") else "")),
                top_n=6,
            )
        elif len(matched_rows) >= 2:
            likely_titles = rec.filmography_db.identify_common_titles(matched_rows, top_n=8)
        if likely_titles:
            (args.save_dir / "likely_titles.json").write_text(
                json.dumps(likely_titles, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("\n=== Identified Movie / TV Show / Entertainment ===")
            for idx_lt, lt in enumerate(likely_titles[:5], start=1):
                reasons_s = f" | {', '.join(lt['match_reasons'])}" if lt.get("match_reasons") else ""
                print(
                    f"  #{idx_lt} {lt['title']} ({lt.get('release_date') or lt.get('year') or '—'}) "
                    f"[{lt.get('title_type')}] — {lt['probability_pct']:.1f}% probability{reasons_s}"
                )
        # Also generate a self-contained HTML webpage report with embedded face crops
        html_hits: list[dict[str, Any]] = []
        for row in report:
            crop_bytes = None
            if row.get("extracted_face"):
                fp = args.save_dir / "faces" / str(row["extracted_face"])
                if fp.exists():
                    crop_bytes = fp.read_bytes()
            h_item = dict(row)
            h_item["face_crop_jpg"] = crop_bytes
            h_item["similarity"] = float(row.get("confidence_pct", 0.0)) / 100.0
            html_hits.append(h_item)
        out_html = generate_html_report(
            html_hits,
            source=src_label,
            out_path=args.save_dir / "report.html",
            likely_titles=likely_titles,
            show_likely_open=bool(args.identify_scene),
        )
        print(f"\nSaved extracted HD human faces, JSON & HTML webpage report to:\n  {out_html.resolve()}")


if __name__ == "__main__":
    main()
