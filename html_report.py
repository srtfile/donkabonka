"""
html_report.py — Generates a sleek, self-contained dark-themed .html webpage for face match results.

Shows:
  - Source media info & summary stats (matched, unmatched, total detections)
  - Live client-side filter/search box
  - Matched person cards with side-by-side Input Straight HD Face + Database Portrait,
    confidence bar, profession, country, timestamps, and clickable TMDB / IMDb links
  - Unmatched characters section with extracted face thumbnails & closest DB candidate
"""

from __future__ import annotations

import base64
from datetime import datetime
import html
import os
from pathlib import Path
from typing import Any


def _to_data_uri(raw: bytes | None) -> str:
    if not raw:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def _file_to_data_uri(path_str: str | None) -> str:
    if not path_str or not os.path.isfile(path_str):
        return ""
    try:
        raw = Path(path_str).read_bytes()
        if not raw:
            return ""
        return _to_data_uri(raw)
    except OSError:
        return ""


def generate_html_report(
    hits: list[dict[str, Any]],
    source: str,
    out_path: Path,
    title: str = "Entertainment Face Recognition Report",
) -> Path:
    """Writes a self-contained modern HTML webpage of matched & unmatched people and returns its Path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    matched = [h for h in hits if h.get("matched", True) and not h.get("db_search", False)]
    unmatched = [h for h in hits if not h.get("matched", True)]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _render_card(rank: int, h: dict[str, Any], is_matched: bool) -> str:
        name = html.escape(str(h.get("name") or "Unknown"))
        prof = html.escape(str(h.get("profession") or ""))
        country = html.escape(str(h.get("country") or ""))
        sim = float(h.get("similarity", float(h.get("confidence_pct", 0.0)) / 100.0))
        pct = int(round(sim * 100))
        tid = h.get("tmdb_id")
        imdb_id = h.get("imdb_id")
        frames = h.get("frame_hits", h.get("appearances"))
        ts_val = h.get("timestamps")
        if isinstance(ts_val, list):
            ts_str = ", ".join(str(x) for x in ts_val[:6])
        else:
            ts_str = str(ts_val or "")

        input_src = _to_data_uri(h.get("face_crop_jpg"))
        db_src = _file_to_data_uri(h.get("local_photo")) or str(h.get("profile_url") or h.get("db_photo") or "")
        if db_src == "N/A":
            db_src = ""

        bar_cls = "high" if sim >= 0.65 else ("med" if sim >= 0.45 else "low")
        tier = "High Accuracy" if sim >= 0.65 else ("Good Match" if sim >= 0.45 else "Benchmark Match")

        thumbs_html = ""
        if is_matched:
            if input_src:
                thumbs_html += (
                    '<div class="thumb-col">'
                    f'<img src="{input_src}" alt="Input Face" loading="lazy">'
                    '<span class="thumb-cap">Input Face</span>'
                    "</div>"
                )
            if db_src:
                thumbs_html += (
                    '<div class="thumb-col">'
                    f'<img src="{html.escape(db_src)}" alt="{name}" loading="lazy">'
                    '<span class="thumb-cap">Database</span>'
                    "</div>"
                )
            else:
                thumbs_html += '<div class="thumb-col"><div class="no-img">No DB Photo</div><span class="thumb-cap">Database</span></div>'
        else:
            if input_src:
                thumbs_html += (
                    '<div class="thumb-col">'
                    f'<img src="{input_src}" alt="Unmatched Face" loading="lazy">'
                    '<span class="thumb-cap">Unmatched</span>'
                    "</div>"
                )
            else:
                thumbs_html += '<div class="thumb-col"><div class="no-img">No Face</div><span class="thumb-cap">Unmatched</span></div>'

        links_html = ""
        if is_matched:
            if tid is not None:
                links_html += f'<a class="pill link" href="https://www.themoviedb.org/person/{int(tid)}" target="_blank">TMDB #{int(tid)}</a>'
            if imdb_id:
                links_html += f'<a class="pill link imdb" href="https://www.imdb.com/name/{html.escape(str(imdb_id))}/" target="_blank">IMDb {html.escape(str(imdb_id))}</a>'

        meta_bits: list[str] = []
        if is_matched:
            meta_bits.append(f'<span class="pill {bar_cls}">{tier} • {pct}% ({sim:.3f})</span>')
            if prof:
                meta_bits.append(f'<span class="pill">{prof}</span>')
            if country and country != "Unknown":
                meta_bits.append(f'<span class="pill">{country}</span>')
        else:
            closest = html.escape(str(h.get("closest_name") or "None"))
            meta_bits.append(f'<span class="pill low">Closest DB: {closest} ({sim:.3f})</span>')

        if frames:
            meta_bits.append(f'<span class="pill">Frames: {int(frames)}</span>')
        if ts_str:
            meta_bits.append(f'<span class="pill">At: {html.escape(ts_str)}</span>')

        bar_html = (
            f'<div class="bar-wrap"><div class="bar {bar_cls}" style="width:{max(2, min(100, pct))}%"></div></div>'
            if is_matched
            else ""
        )

        # Render full contribution stats + expandable Movies / TV Shows / Other filmography lists
        film_html = ""
        film = h.get("filmography")
        if is_matched and isinstance(film, dict):
            s = film.get("summary") or {}
            movies = film.get("movies") or []
            tv_shows = film.get("tv_shows") or []
            other = film.get("other") or []

            contrib_html = (
                '<div class="contrib-bar">'
                f'<span>🎬 Movies: <b>{s.get("total_movies", len(movies))}</b> (acting: {s.get("acting_movies", 0)})</span>'
                f'<span>📺 TV Shows: <b>{s.get("total_tv_shows", len(tv_shows))}</b> (acting: {s.get("acting_tv_shows", 0)})</span>'
                f'<span>🎞 Other: <b>{s.get("other_titles", len(other))}</b></span>'
                f'<span>⭐ Total Credits: <b>{s.get("total_all_credits", 0)}</b></span>'
                "</div>"
            )

            def _render_list(sec_title: str, items: list[dict[str, Any]]) -> str:
                if not items:
                    return ""
                li_rows = []
                for it in items:
                    t = html.escape(str(it.get("title") or "Unknown"))
                    yr = html.escape(str(it.get("year") or "????"))
                    role = html.escape(str(it.get("role") or "cast"))
                    char_raw = str(it.get("character") or "").strip()
                    char_s = f' <span class="char">as "{html.escape(char_raw)}"</span>' if char_raw else ""
                    rat = f' <span class="rat">★ {it["imdb_rating"]}</span>' if it.get("imdb_rating") else ""
                    eps = f' <span class="eps">({it["episodes"]} ep)</span>' if it.get("episodes") else ""
                    lnk = it.get("imdb_url") or it.get("tmdb_url") or ""
                    title_el = f'<a href="{html.escape(lnk)}" target="_blank">{t}</a>' if lnk else t
                    li_rows.append(
                        f'<li><b>{title_el}</b> ({yr}) — <span class="role-tag">{role}</span>{char_s}{eps}{rat}</li>'
                    )
                return f'<div class="film-sec"><h4>{sec_title} ({len(items)})</h4><ul>{"".join(li_rows)}</ul></div>'

            lists_html = (
                _render_list("Movies", movies)
                + _render_list("TV Shows", tv_shows)
                + _render_list("Other Works (Shorts / Video / Specials)", other)
            )
            details_html = (
                f'<details class="film-details"><summary>View Filmography &amp; Roles '
                f'({len(movies)} Movies • {len(tv_shows)} TV • {len(other)} Other)</summary>{lists_html}</details>'
                if lists_html
                else ""
            )
            film_html = contrib_html + details_html

        badge_prefix = f"#{rank}" if is_matched else "?"
        card_cls = "card matched" if is_matched else "card unmatched"
        search_text = html.escape(f"{name} {prof} {country} {tid or ''} {imdb_id or ''}".lower())

        return (
            f'<div class="{card_cls}" data-search="{search_text}">'
            f'  <div class="thumbs">{thumbs_html}</div>'
            f'  <div class="info">'
            f'    <div class="card-head"><span class="rank">{badge_prefix}</span><h3>{name}</h3></div>'
            f"    {bar_html}"
            f'    <div class="pills">{"".join(meta_bits)}{links_html}</div>'
            f"    {film_html}"
            f"  </div>"
            f"</div>"
        )

    matched_cards = "\n".join(_render_card(i, h, True) for i, h in enumerate(matched, start=1))
    unmatched_cards = "\n".join(_render_card(i, h, False) for i, h in enumerate(unmatched, start=1))

    if not matched_cards:
        matched_cards = '<div class="empty">No matched people met the similarity benchmark.</div>'

    unmatched_section = ""
    if unmatched_cards:
        unmatched_section = f"""
        <section>
          <h2>Unmatched Human Characters ({len(unmatched)})</h2>
          <div class="grid">{unmatched_cards}</div>
        </section>
        """

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0d1117; --panel: #161b22; --card: #0f141c; --border: #2b313a;
      --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
      --high: #3fb950; --med: #d29922; --low: #f85149;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px; background: var(--bg); color: var(--text);
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }}
    .wrap {{ max-width: 1280px; margin: 0 auto; }}
    header {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px 24px; margin-bottom: 20px;
    }}
    header h1 {{ margin: 0 0 8px; font-size: 22px; }}
    .source {{ color: var(--muted); font-size: 13px; word-break: break-all; margin-bottom: 14px; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    .stat {{
      background: #1c2333; border: 1px solid #2b3a55; color: #79c0ff;
      padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    }}
    .filter-row {{ margin-top: 14px; }}
    .filter-row input {{
      width: 100%; max-width: 420px; padding: 9px 12px; border-radius: 8px;
      background: #0d1117; border: 1px solid #30363d; color: var(--text); font-size: 13px;
    }}
    h2 {{ font-size: 16px; color: #c9d1d9; margin: 22px 0 12px; }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 14px;
    }}
    .card {{
      display: flex; gap: 14px; background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px; align-items: flex-start;
    }}
    .card.unmatched {{ border-style: dashed; opacity: 0.92; }}
    .thumbs {{ display: flex; gap: 8px; flex-shrink: 0; }}
    .thumb-col {{ display: flex; flex-direction: column; align-items: center; gap: 4px; }}
    .thumb-col img, .no-img {{
      width: 84px; height: 108px; object-fit: cover; border-radius: 7px;
      border: 1px solid #30363d; background: #0d1117;
    }}
    .no-img {{
      display: flex; align-items: center; justify-content: center;
      color: var(--muted); font-size: 11px; text-align: center; padding: 6px;
    }}
    .thumb-cap {{ font-size: 11px; color: var(--muted); }}
    .info {{ flex: 1; min-width: 0; }}
    .card-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }}
    .rank {{
      background: #21262d; color: var(--accent); padding: 2px 8px;
      border-radius: 6px; font-size: 12px; font-weight: 700;
    }}
    .card-head h3 {{ margin: 0; font-size: 16px; color: #fff; }}
    .bar-wrap {{
      height: 7px; background: #21262d; border-radius: 4px; overflow: hidden; margin-bottom: 10px;
    }}
    .bar.high {{ height: 100%; background: var(--high); }}
    .bar.med  {{ height: 100%; background: var(--med); }}
    .bar.low  {{ height: 100%; background: var(--low); }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill {{
      background: #21262d; color: #c9d1d9; border-radius: 6px;
      padding: 3px 8px; font-size: 11.5px; text-decoration: none;
    }}
    .pill.high {{ background: rgba(63,185,80,0.16); color: #3fb950; font-weight: 600; }}
    .pill.med  {{ background: rgba(210,153,34,0.16); color: #d29922; font-weight: 600; }}
    .pill.low  {{ background: rgba(248,81,73,0.16); color: #f85149; font-weight: 600; }}
    .pill.link {{ background: rgba(88,166,255,0.15); color: #79c0ff; }}
    .pill.link.imdb {{ background: rgba(245,197,24,0.16); color: #f5c518; }}
    .pill.link:hover {{ filter: brightness(1.2); }}
    .contrib-bar {{
      display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; padding: 7px 10px;
      background: #0d1117; border: 1px solid #262c36; border-radius: 7px; font-size: 12px; color: #c9d1d9;
    }}
    .film-details {{ margin-top: 8px; background: #0d1117; border: 1px solid #262c36; border-radius: 7px; padding: 8px 10px; }}
    .film-details summary {{ cursor: pointer; font-size: 12px; font-weight: 600; color: var(--accent); }}
    .film-sec h4 {{ margin: 10px 0 6px; font-size: 12.5px; color: #e6edf3; border-bottom: 1px solid #21262d; padding-bottom: 4px; }}
    .film-sec ul {{ margin: 0; padding-left: 18px; max-height: 220px; overflow-y: auto; font-size: 12px; line-height: 1.55; }}
    .film-sec a {{ color: #79c0ff; text-decoration: none; }}
    .film-sec a:hover {{ text-decoration: underline; }}
    .role-tag {{ background: #21262d; color: #a5d6ff; padding: 1px 6px; border-radius: 4px; font-size: 11px; }}
    .char {{ color: #8b949e; font-style: italic; }}
    .rat {{ color: #f5c518; font-weight: 600; }}
    .eps {{ color: #8b949e; }}
    .empty {{ color: var(--muted); padding: 24px; text-align: center; background: var(--panel); border-radius: 10px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{html.escape(title)}</h1>
      <div class="source">Source: {html.escape(source)}</div>
      <div class="stats">
        <span class="stat">Matched: {len(matched)}</span>
        <span class="stat">Unmatched: {len(unmatched)}</span>
        <span class="stat">Generated: {now_str}</span>
      </div>
      <div class="filter-row">
        <input id="q" type="text" placeholder="Filter results by name, profession, country, TMDB/IMDb ID...">
      </div>
    </header>

    <section>
      <h2>Matched People ({len(matched)})</h2>
      <div class="grid">{matched_cards}</div>
    </section>

    {unmatched_section}
  </div>
  <script>
    document.getElementById('q').addEventListener('input', function(e) {{
      const v = e.target.value.trim().toLowerCase();
      document.querySelectorAll('.card').forEach(c => {{
        c.style.display = (!v || (c.dataset.search || '').includes(v)) ? '' : 'none';
      }});
    }});
  </script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
