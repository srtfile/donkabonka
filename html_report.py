"""
html_report.py — Generates a sleek, self-contained dark-themed .html webpage for face match results
and full career filmography:
  - Person Date of Birth & Current Age
  - Latest-year-first Movies, TV Shows, and Other works
  - Poster thumbnails for each Movie / TV Show / Other title
  - Official YouTube Trailer + Official YouTube links + IMDb & TMDB links
"""

from __future__ import annotations

import base64
from datetime import datetime
import html
import os
from pathlib import Path
from typing import Any

from filmography_db import compute_age_info, make_youtube_links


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


def _role_class(role: str) -> str:
    r = role.lower()
    if "act" in r:
        return "role-actor"
    if "direct" in r:
        return "role-director"
    if "produc" in r:
        return "role-producer"
    if "writ" in r:
        return "role-writer"
    return "role-other"


def _fast_poster_url(url: str) -> str:
    if not url:
        return ""
    return url.replace("/t/p/w500/", "/t/p/w185/")


def _full_poster_url(url: str) -> str:
    if not url:
        return ""
    return url.replace("/t/p/w185/", "/t/p/original/").replace("/t/p/w500/", "/t/p/original/")


def _fmt_release_date(release_date: str | None, year: int | str | None) -> str:
    """Formats an exact release date (e.g. '1999-10-15' -> 'Oct 15, 1999') with year fallback."""
    rd = str(release_date or "").strip()
    if len(rd) >= 10 and rd[4] == "-" and rd[7] == "-":
        try:
            dt = datetime.strptime(rd[:10], "%Y-%m-%d")
            return dt.strftime("%b %d, %Y")
        except ValueError:
            return rd[:10]
    if rd:
        return rd
    return str(year) if year else "—"


def generate_html_report(
    hits: list[dict[str, Any]],
    source: str,
    out_path: Path,
    title: str = "Entertainment Face Recognition & Filmography Report",
    likely_titles: list[dict[str, Any]] | None = None,
    show_likely_open: bool = False,
) -> Path:
    """Writes a self-contained modern HTML webpage of matched & unmatched people and returns its Path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    matched = [h for h in hits if h.get("matched", True)]
    unmatched = [h for h in hits if not h.get("matched", True)]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _render_card(rank: int, h: dict[str, Any], is_matched: bool) -> str:
        name = html.escape(str(h.get("name") or "Unknown"))
        prof = html.escape(str(h.get("profession") or ""))
        country = html.escape(str(h.get("country") or ""))
        is_db_search = bool(h.get("db_search", False))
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

        film = h.get("filmography")
        p_info = (film.get("person_info") if isinstance(film, dict) else None) or {}
        if not p_info.get("display") and h.get("birthday"):
            p_info = compute_age_info(birthday=str(h["birthday"]))
        age_display = str(p_info.get("display") or "")

        input_src = _to_data_uri(h.get("face_crop_jpg"))
        db_src = _file_to_data_uri(h.get("local_photo")) or str(h.get("profile_url") or h.get("db_photo") or "")
        if db_src == "N/A":
            db_src = ""

        bar_cls = "high" if sim >= 0.65 else ("med" if sim >= 0.45 else "low")
        tier = "High Accuracy" if sim >= 0.65 else ("Good Match" if sim >= 0.45 else "Benchmark Match")

        thumbs_html = ""
        if is_matched:
            if input_src and not is_db_search:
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
        socials_html = ""
        if is_matched:
            if tid is not None:
                links_html += f'<a class="pill link" href="https://www.themoviedb.org/person/{int(tid)}" target="_blank" rel="noopener">TMDB #{int(tid)}</a>'
            if imdb_id:
                links_html += f'<a class="pill link imdb" href="https://www.imdb.com/name/{html.escape(str(imdb_id))}/" target="_blank" rel="noopener">IMDb {html.escape(str(imdb_id))}</a>'
            socials = (film.get("socials") if isinstance(film, dict) else None) or []
            if socials:
                s_icons = {
                    "wikipedia": "📖", "instagram": "📷", "facebook": "📘", "youtube": "▶",
                    "twitter": "𝕏", "tiktok": "🎵", "threads": "🧵", "weibo": "🌐",
                    "vk": "💬", "telegram": "✈", "snapchat": "👻", "bluesky": "🦋",
                    "linkedin": "💼", "spotify": "🎧", "website": "🌐", "wikidata": "📚",
                }
                s_pills = []
                for soc in socials:
                    plat = str(soc.get("platform") or "website")
                    lbl = html.escape(str(soc.get("label") or plat.title()))
                    hdl = html.escape(str(soc.get("handle") or ""))
                    url = html.escape(str(soc.get("url") or ""))
                    if not url:
                        continue
                    ico = s_icons.get(plat, "🔗")
                    s_pills.append(
                        f'<a class="soc-pill soc-{html.escape(plat)}" href="{url}" target="_blank" rel="noopener">'
                        f'{ico} {lbl}' + (f' <span class="soc-hdl">{hdl}</span>' if hdl and hdl != lbl else '') + '</a>'
                    )
                if s_pills:
                    socials_html = f'<div class="socials-row">{"".join(s_pills)}</div>'

        meta_bits: list[str] = []
        if is_matched:
            if is_db_search:
                meta_bits.append('<span class="pill high">Indexed in .npz</span>')
            else:
                meta_bits.append(f'<span class="pill {bar_cls}">{tier} • {pct}% ({sim:.3f})</span>')
            if age_display:
                meta_bits.append(f'<span class="pill age">🎂 {html.escape(age_display)}</span>')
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
            if (is_matched and not is_db_search)
            else ""
        )

        # Render styled contribution stat cards + latest-year-first tabbed Movies / TV Shows / Other with posters & YouTube links
        film_html = ""
        if is_matched and isinstance(film, dict):
            s = film.get("summary") or {}
            def _latest_sort_key(x: dict[str, Any]) -> tuple[int, str, float]:
                yr = int(x.get("year") or 0)
                rd = str(x.get("release_date") or "")
                rd_sort = rd[:10] if len(rd) >= 10 else f"{yr:04d}-00-00"
                return (yr, rd_sort, float(x.get("imdb_rating") or 0.0))

            movies = sorted(film.get("movies") or [], key=_latest_sort_key, reverse=True)
            tv_shows = sorted(film.get("tv_shows") or [], key=_latest_sort_key, reverse=True)
            other = sorted(film.get("other") or [], key=_latest_sort_key, reverse=True)

            contrib_html = (
                '<div class="contrib-grid">'
                f'<div class="cstat c-mov"><span class="clbl">🎬 Movies</span><span class="cval">{s.get("total_movies", len(movies))}</span><span class="csub">{s.get("acting_movies", 0)} acting</span></div>'
                f'<div class="cstat c-tv"><span class="clbl">📺 TV Shows</span><span class="cval">{s.get("total_tv_shows", len(tv_shows))}</span><span class="csub">{s.get("acting_tv_shows", 0)} acting</span></div>'
                f'<div class="cstat c-oth"><span class="clbl">🎞 Other</span><span class="cval">{s.get("other_titles", len(other))}</span><span class="csub">shorts / specials</span></div>'
                f'<div class="cstat c-tot"><span class="clbl">⭐ Total Credits</span><span class="cval">{s.get("total_all_credits", 0)}</span><span class="csub">all roles</span></div>'
                "</div>"
            )

            top5 = film.get("top_5_movies") or movies[:5]
            top5_html = ""
            if top5:
                t5_cards: list[str] = []
                for idx5, m5 in enumerate(top5[:5], start=1):
                    mt = html.escape(str(m5.get("title") or "Unknown"))
                    m_rel = html.escape(_fmt_release_date(m5.get("release_date"), m5.get("year")))
                    m_rat = f'<span class="rat">★ {float(m5["imdb_rating"]):.1f}</span>' if m5.get("imdb_rating") is not None else ""
                    m_pr = str(m5.get("poster_url") or "")
                    m_p = _fast_poster_url(m_pr)
                    m_pb = _full_poster_url(m_pr)
                    m_img = (
                        f'<img class="top5-poster zoomable" src="{html.escape(m_p)}" '
                        f'data-full="{html.escape(m_pb)}" data-cap="{mt} ({m_rel})" '
                        f'alt="{mt}" title="Click to view full-size poster" loading="lazy">'
                        if m_p else '<div class="top5-poster-ph">🎬</div>'
                    )
                    m_links = []
                    if m5.get("stream_tmdb_url"):
                        m_links.append(f'<a class="mini-lnk stream" href="{html.escape(str(m5["stream_tmdb_url"]))}" target="_blank" rel="noopener">▶ Stream</a>')
                    elif m5.get("stream_imdb_url"):
                        m_links.append(f'<a class="mini-lnk stream-imdb" href="{html.escape(str(m5["stream_imdb_url"]))}" target="_blank" rel="noopener">▶ Stream</a>')
                    if m5.get("youtube_trailer_url"):
                        m_links.append(f'<a class="mini-lnk yt-tr" href="{html.escape(str(m5["youtube_trailer_url"]))}" target="_blank" rel="noopener">▶ Trailer</a>')
                    p5_items = []
                    if m5.get("primesrc_tmdb_url"):
                        p5_items.append(f'<a href="{html.escape(str(m5["primesrc_tmdb_url"]))}" target="_blank" rel="noopener">PrimeSrc (TMDB)</a>')
                    if m5.get("primesrc_imdb_url"):
                        p5_items.append(f'<a href="{html.escape(str(m5["primesrc_imdb_url"]))}" target="_blank" rel="noopener">PrimeSrc (IMDb)</a>')
                    if p5_items:
                        m_links.append(f'<details class="stream-menu"><summary>▾ More</summary><div class="stream-drop">{"".join(p5_items)}</div></details>')
                    t5_cards.append(
                        '<div class="top5-card">'
                        f'  {m_img}'
                        '  <div class="top5-info">'
                        f'    <div class="top5-title"><span class="top5-num">#{idx5}</span> {mt}</div>'
                        f'    <div class="top5-date">📅 {m_rel} {m_rat}</div>'
                        f'    <div class="row-links">{"".join(m_links)}</div>'
                        '  </div>'
                        '</div>'
                    )
                top5_html = (
                    '<div class="top5-wrap">'
                    '  <div class="top5-head">🎬 Latest 5 Movies (Exact Release Date)</div>'
                    f'  <div class="top5-grid">{"".join(t5_cards)}</div>'
                    '</div>'
                )

            def _render_rows(items: list[dict[str, Any]], empty_msg: str, icon: str, media_hint: str) -> str:
                if not items:
                    return f'<div class="film-empty">{html.escape(empty_msg)}</div>'
                rows = []
                for it in items:
                    t_raw = str(it.get("title") or "Unknown")
                    t = html.escape(t_raw)
                    yr = str(it.get("year") or "")
                    eyr = str(it.get("end_year") or "")
                    rel_exact = _fmt_release_date(it.get("release_date"), yr)
                    yr_s = f"{yr}–{eyr}" if (yr and eyr and eyr != yr) else rel_exact
                    role_raw = str(it.get("role") or "cast")
                    role_disp = html.escape(role_raw.replace("_", " ").title())
                    rcls = _role_class(role_raw)
                    char_raw = str(it.get("character") or "").strip()
                    char_s = f'<span class="char">as “{html.escape(char_raw)}”</span>' if char_raw else ""
                    rat = f'<span class="rat">★ {float(it["imdb_rating"]):.1f}</span>' if it.get("imdb_rating") is not None else ""
                    eps = f'<span class="eps">{int(it["episodes"])} ep</span>' if it.get("episodes") else ""

                    poster_raw = str(it.get("poster_url") or "")
                    poster = _fast_poster_url(poster_raw)
                    poster_big = _full_poster_url(poster_raw)
                    if poster:
                        poster_el = (
                            f'<img class="title-poster zoomable" src="{html.escape(poster)}" '
                            f'data-full="{html.escape(poster_big)}" data-cap="{t} ({html.escape(yr_s)})" '
                            f'alt="{t}" title="Click to view full-size poster" loading="lazy">'
                        )
                    else:
                        poster_el = f'<div class="title-poster-ph">{icon}</div>'

                    yt_tr = str(it.get("youtube_trailer_url") or "")
                    yt_off = str(it.get("youtube_official_url") or "")
                    is_tv_it = it.get("media_type") == "tv" or it.get("title_type") in ("tvSeries", "tvMiniSeries")
                    st_tmdb = str(it.get("stream_tmdb_url") or "")
                    st_imdb = str(it.get("stream_imdb_url") or "")
                    pr_tmdb = str(it.get("primesrc_tmdb_url") or "")
                    pr_imdb = str(it.get("primesrc_imdb_url") or "")
                    if not st_tmdb and it.get("tmdb_id"):
                        st_tmdb = (
                            f"https://vixsrc.to/tv/{int(it['tmdb_id'])}/1/1"
                            if is_tv_it else f"https://vixsrc.to/movie/{int(it['tmdb_id'])}"
                        )
                    if not st_imdb and it.get("imdb_id"):
                        st_imdb = (
                            f"https://vixsrc.to/tv/{it['imdb_id']}/1/1"
                            if is_tv_it else f"https://vixsrc.to/movie/{it['imdb_id']}"
                        )
                    if not pr_tmdb and it.get("tmdb_id"):
                        pr_tmdb = (
                            f"https://primesrc.me/embed/tv?tmdb={int(it['tmdb_id'])}&season=1&episode=1"
                            if is_tv_it else f"https://primesrc.me/embed/movie?tmdb={int(it['tmdb_id'])}"
                        )
                    if not pr_imdb and it.get("imdb_id"):
                        pr_imdb = (
                            f"https://primesrc.me/embed/tv?imdb={it['imdb_id']}&season=1&episode=1"
                            if is_tv_it else f"https://primesrc.me/embed/movie?imdb={it['imdb_id']}"
                        )

                    ext_links = []
                    if st_tmdb:
                        ext_links.append(f'<a class="mini-lnk stream" href="{html.escape(st_tmdb)}" target="_blank" rel="noopener">▶ Watch Stream (TMDB)</a>')
                    if st_imdb:
                        ext_links.append(f'<a class="mini-lnk stream-imdb" href="{html.escape(st_imdb)}" target="_blank" rel="noopener">▶ Watch Stream (IMDb)</a>')
                    pr_sub = []
                    if pr_tmdb:
                        pr_sub.append(f'<a href="{html.escape(pr_tmdb)}" target="_blank" rel="noopener">PrimeSrc (TMDB)</a>')
                    if pr_imdb:
                        pr_sub.append(f'<a href="{html.escape(pr_imdb)}" target="_blank" rel="noopener">PrimeSrc (IMDb)</a>')
                    if pr_sub:
                        ext_links.append(f'<details class="stream-menu"><summary>▾ More Streams</summary><div class="stream-drop">{"".join(pr_sub)}</div></details>')
                    if yt_tr:
                        ext_links.append(f'<a class="mini-lnk yt-tr" href="{html.escape(yt_tr)}" target="_blank" rel="noopener">▶ Official Trailer</a>')
                    if yt_off and yt_off != yt_tr:
                        ext_links.append(f'<a class="mini-lnk yt-off" href="{html.escape(yt_off)}" target="_blank" rel="noopener">▶ Official YouTube</a>')
                    elif yt_off:
                        ext_links.append(f'<a class="mini-lnk yt-off" href="{html.escape(yt_off)}" target="_blank" rel="noopener">▶ Official YouTube</a>')
                    if it.get("imdb_url"):
                        ext_links.append(f'<a class="mini-lnk imdb" href="{html.escape(str(it["imdb_url"]))}" target="_blank" rel="noopener">IMDb</a>')
                    if it.get("tmdb_url"):
                        ext_links.append(f'<a class="mini-lnk tmdb" href="{html.escape(str(it["tmdb_url"]))}" target="_blank" rel="noopener">TMDB</a>')

                    rows.append(
                        f'<div class="film-row" data-fsearch="{html.escape((t_raw + " " + yr_s + " " + role_disp + " " + char_raw).lower())}">'
                        f'  {poster_el}'
                        '  <div class="film-body">'
                        '    <div class="film-main">'
                        f'      <span class="film-title">{t}</span>'
                        f'      <span class="film-yr">{html.escape(yr_s)}</span>'
                        f'      <span class="role-tag {rcls}">{role_disp}</span>'
                        f"      {char_s}{eps}{rat}"
                        "    </div>"
                        f'    <div class="row-links">{"".join(ext_links)}</div>'
                        "  </div>"
                        "</div>"
                    )
                return "".join(rows)

            cid = f"c{rank}"
            open_attr = " open" if rank <= 3 else ""
            tabs_html = (
                f'<details class="film-box"{open_attr}>'
                f'  <summary>Complete Filmography &amp; Roles (Latest → Earliest) — {len(movies)} Movies • {len(tv_shows)} TV Shows • {len(other)} Other</summary>'
                f'  <div class="film-toolbar">'
                f'    <div class="ftabs" data-card="{cid}">'
                f'      <button type="button" class="ftab active" data-tab="{cid}-mov">🎬 Movies ({len(movies)})</button>'
                f'      <button type="button" class="ftab" data-tab="{cid}-tv">📺 TV Shows ({len(tv_shows)})</button>'
                f'      <button type="button" class="ftab" data-tab="{cid}-oth">🎞 Other ({len(other)})</button>'
                "    </div>"
                f'    <input class="film-search" type="text" placeholder="Search title, year (e.g. 1995), role, character...">'
                "  </div>"
                f'  <div class="fpanel active" id="{cid}-mov">{_render_rows(movies, "No movie credits found.", "🎬", "movie")}</div>'
                f'  <div class="fpanel" id="{cid}-tv">{_render_rows(tv_shows, "No TV show credits found.", "📺", "tv series")}</div>'
                f'  <div class="fpanel" id="{cid}-oth">{_render_rows(other, "No other credits found.", "🎞", "")}</div>'
                "</details>"
            )
            film_html = contrib_html + top5_html + tabs_html

        badge_prefix = f"#{rank}" if is_matched else "?"
        card_cls = "card matched" if is_matched else "card unmatched"
        search_text = html.escape(f"{name} {prof} {country} {tid or ''} {imdb_id or ''} {age_display}".lower())

        return (
            f'<div class="{card_cls}" data-search="{search_text}">'
            f'  <div class="card-top">'
            f'    <div class="thumbs">{thumbs_html}</div>'
            f'    <div class="info">'
            f'      <div class="card-head"><span class="rank">{badge_prefix}</span><h3>{name}</h3></div>'
            f"      {bar_html}"
            f'      <div class="pills">{"".join(meta_bits)}{links_html}</div>'
            f"      {socials_html}"
            f"    </div>"
            f"  </div>"
            f"  {film_html}"
            f"</div>"
        )

    matched_cards = "\n".join(_render_card(i, h, True) for i, h in enumerate(matched, start=1))
    unmatched_cards = "\n".join(_render_card(i, h, False) for i, h in enumerate(unmatched, start=1))

    likely_section = ""
    if likely_titles:
        lt_cards: list[str] = []
        for l_idx, lt in enumerate(likely_titles[:6], start=1):
            l_title = html.escape(str(lt.get("title") or "Unknown"))
            l_rel = html.escape(_fmt_release_date(lt.get("release_date"), lt.get("year")))
            l_prob = float(lt.get("probability_pct") or 0.0)
            l_type = html.escape(str(lt.get("title_type") or "Title").replace("tv", "TV ").strip().title())
            l_rat = f'<span class="rat">★ {float(lt["imdb_rating"]):.1f}</span>' if lt.get("imdb_rating") is not None else ""
            l_cnt = f'{int(lt.get("matched_count") or 0)}/{int(lt.get("total_matched") or 0)} matched cast'
            l_pr = str(lt.get("poster_url") or "")
            l_p = _fast_poster_url(l_pr)
            l_pb = _full_poster_url(l_pr)
            l_img = (
                f'<img class="lt-poster zoomable" src="{html.escape(l_p)}" data-full="{html.escape(l_pb)}" '
                f'data-cap="{l_title} ({l_rel})" title="Click to view full-size poster" loading="lazy">'
                if l_p else '<div class="lt-poster-ph">🎬</div>'
            )
            cast_bits = []
            for mc in (lt.get("matched_cast") or []):
                cn = html.escape(str(mc.get("name") or ""))
                cr = html.escape(str(mc.get("role") or ""))
                ch = html.escape(str(mc.get("character") or ""))
                c_txt = f"<b>{cn}</b>" + (f" ({cr})" if cr else "") + (f' as <i>“{ch}”</i>' if ch else "")
                cast_bits.append(f'<span class="lt-cast-chip">{c_txt}</span>')
            l_links = []
            if lt.get("stream_tmdb_url"):
                l_links.append(f'<a class="mini-lnk stream" href="{html.escape(str(lt["stream_tmdb_url"]))}" target="_blank" rel="noopener">▶ Watch Stream (TMDB)</a>')
            if lt.get("stream_imdb_url"):
                l_links.append(f'<a class="mini-lnk stream-imdb" href="{html.escape(str(lt["stream_imdb_url"]))}" target="_blank" rel="noopener">▶ Watch Stream (IMDb)</a>')
            lp_sub = []
            if lt.get("primesrc_tmdb_url"):
                lp_sub.append(f'<a href="{html.escape(str(lt["primesrc_tmdb_url"]))}" target="_blank" rel="noopener">PrimeSrc (TMDB)</a>')
            if lt.get("primesrc_imdb_url"):
                lp_sub.append(f'<a href="{html.escape(str(lt["primesrc_imdb_url"]))}" target="_blank" rel="noopener">PrimeSrc (IMDb)</a>')
            if lp_sub:
                l_links.append(f'<details class="stream-menu"><summary>▾ More Streams</summary><div class="stream-drop">{"".join(lp_sub)}</div></details>')
            if lt.get("youtube_trailer_url"):
                l_links.append(f'<a class="mini-lnk yt-tr" href="{html.escape(str(lt["youtube_trailer_url"]))}" target="_blank" rel="noopener">▶ Official Trailer</a>')
            if lt.get("imdb_url"):
                l_links.append(f'<a class="mini-lnk imdb" href="{html.escape(str(lt["imdb_url"]))}" target="_blank" rel="noopener">IMDb</a>')
            if lt.get("tmdb_url"):
                l_links.append(f'<a class="mini-lnk tmdb" href="{html.escape(str(lt["tmdb_url"]))}" target="_blank" rel="noopener">TMDB</a>')

            l_reasons = "".join(
                f'<span class="pill" style="background:rgba(56,189,248,0.14);color:#7dd3fc;">{html.escape(str(rs))}</span>'
                for rs in (lt.get("match_reasons") or [])
            )
            best_cls = " lt-best" if l_idx == 1 else ""
            lt_cards.append(
                f'<div class="lt-card{best_cls}">'
                f'  {l_img}'
                '  <div class="lt-body">'
                '    <div class="lt-head">'
                f'      <span class="lt-rank">#{l_idx}</span>'
                f'      <span class="lt-title">{l_title}</span>'
                f'      <span class="film-yr">📅 {l_rel}</span>'
                f'      <span class="pill">{l_type}</span>'
                f'      <span class="pill high">{l_cnt}</span>'
                f'      {l_reasons}'
                f'      {l_rat}'
                f'      <span class="lt-prob">{l_prob:.1f}% Match</span>'
                '    </div>'
                f'    <div class="bar-wrap"><div class="bar high" style="width:{max(3, min(100, int(round(l_prob))))}%"></div></div>'
                f'    <div class="lt-cast-row">{"".join(cast_bits)}</div>'
                f'    <div class="row-links" style="margin-top:8px;">{"".join(l_links)}</div>'
                '  </div>'
                '</div>'
            )
        chk_attr = " checked" if show_likely_open else ""
        disp_style = "flex" if show_likely_open else "none"
        likely_section = f"""
        <section class="lt-section">
          <label class="prob-toggle">
            <input id="toggleProb" type="checkbox"{chk_attr}>
            <span>🎯 Show Movie / TV Show Probability Report ({len(lt_cards)} candidate{'s' if len(lt_cards) != 1 else ''})</span>
          </label>
          <div id="likelyList" class="lt-list" style="display:{disp_style};">{"".join(lt_cards)}</div>
        </section>
        """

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
      --bg: #0b0f17; --panel: #131926; --panel-2: #0f1420; --border: #243044;
      --text: #e6edf3; --muted: #8b9bb4; --accent: #58a6ff;
      --high: #3fb950; --med: #e3b341; --low: #f85149;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px 20px; background: radial-gradient(circle at top, #131b2e 0%, var(--bg) 55%);
      color: var(--text); font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    header {{
      background: linear-gradient(135deg, #161f33 0%, #111827 100%);
      border: 1px solid var(--border); border-radius: 14px;
      padding: 22px 26px; margin-bottom: 24px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.35);
    }}
    header h1 {{ margin: 0 0 6px; font-size: 23px; letter-spacing: -0.2px; color: #fff; }}
    .source {{ color: var(--muted); font-size: 13px; word-break: break-all; margin-bottom: 14px; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    .stat {{
      background: rgba(88,166,255,0.12); border: 1px solid rgba(88,166,255,0.28); color: #93c5fd;
      padding: 5px 13px; border-radius: 999px; font-size: 12px; font-weight: 600;
    }}
    .filter-row {{ margin-top: 14px; }}
    .filter-row input {{
      width: 100%; max-width: 460px; padding: 10px 14px; border-radius: 9px;
      background: #0b101b; border: 1px solid #2b384f; color: var(--text); font-size: 13px;
      outline: none;
    }}
    .filter-row input:focus {{ border-color: var(--accent); }}
    h2 {{ font-size: 16px; color: #cbd5e1; margin: 24px 0 14px; letter-spacing: 0.2px; }}
    .grid {{ display: flex; flex-direction: column; gap: 18px; }}
    .card {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px;
      box-shadow: 0 6px 22px rgba(0,0,0,0.28);
    }}
    .card.unmatched {{ border-style: dashed; opacity: 0.92; }}
    .card-top {{ display: flex; gap: 16px; align-items: flex-start; }}
    .thumbs {{ display: flex; gap: 10px; flex-shrink: 0; }}
    .thumb-col {{ display: flex; flex-direction: column; align-items: center; gap: 5px; }}
    .thumb-col img, .no-img {{
      width: 92px; height: 118px; object-fit: cover; border-radius: 9px;
      border: 1px solid #303d54; background: #0b0f17;
    }}
    .no-img {{
      display: flex; align-items: center; justify-content: center;
      color: var(--muted); font-size: 11px; text-align: center; padding: 6px;
    }}
    .thumb-cap {{ font-size: 11px; color: var(--muted); font-weight: 600; }}
    .info {{ flex: 1; min-width: 0; }}
    .card-head {{ display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }}
    .rank {{
      background: linear-gradient(135deg, #1f6feb, #3b82f6); color: #fff;
      padding: 3px 9px; border-radius: 7px; font-size: 12px; font-weight: 700;
    }}
    .card-head h3 {{ margin: 0; font-size: 20px; color: #fff; }}
    .bar-wrap {{
      height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 11px;
    }}
    .bar.high {{ height: 100%; background: linear-gradient(90deg, #2ea043, #3fb950); }}
    .bar.med  {{ height: 100%; background: linear-gradient(90deg, #d29922, #f0b429); }}
    .bar.low  {{ height: 100%; background: linear-gradient(90deg, #da3633, #f85149); }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 7px; }}
    .pill {{
      background: #1c2436; border: 1px solid #2a364d; color: #cbd5e1; border-radius: 7px;
      padding: 4px 9px; font-size: 12px; text-decoration: none;
    }}
    .pill.high {{ background: rgba(63,185,80,0.16); border-color: rgba(63,185,80,0.35); color: #56d364; font-weight: 600; }}
    .pill.med  {{ background: rgba(227,179,65,0.16); border-color: rgba(227,179,65,0.35); color: #f0b429; font-weight: 600; }}
    .pill.low  {{ background: rgba(248,81,73,0.16); border-color: rgba(248,81,73,0.35); color: #ff7b72; font-weight: 600; }}
    .pill.age  {{ background: rgba(167,139,250,0.16); border-color: rgba(167,139,250,0.35); color: #d8b4fe; font-weight: 600; }}
    .pill.link {{ background: rgba(88,166,255,0.14); border-color: rgba(88,166,255,0.35); color: #79c0ff; font-weight: 600; }}
    .pill.link.imdb {{ background: rgba(245,197,24,0.14); border-color: rgba(245,197,24,0.35); color: #f5c518; }}
    .pill.link:hover {{ filter: brightness(1.2); }}
    .socials-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; }}
    .soc-pill {{
      display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px;
      border-radius: 999px; font-size: 11.5px; font-weight: 600; text-decoration: none;
      border: 1px solid transparent; transition: filter 0.15s ease, transform 0.15s ease;
    }}
    .soc-pill:hover {{ filter: brightness(1.2); transform: translateY(-1px); }}
    .soc-hdl {{ opacity: 0.82; font-weight: 500; }}
    .soc-wikipedia {{ background: rgba(248,250,252,0.14); border-color: rgba(248,250,252,0.34); color: #f8fafc; }}
    .soc-instagram {{ background: rgba(236,72,153,0.16); border-color: rgba(236,72,153,0.38); color: #f9a8d4; }}
    .soc-facebook  {{ background: rgba(59,130,246,0.18); border-color: rgba(59,130,246,0.40); color: #93c5fd; }}
    .soc-youtube   {{ background: rgba(239,68,68,0.18); border-color: rgba(239,68,68,0.40); color: #fca5a5; }}
    .soc-twitter   {{ background: rgba(148,163,184,0.16); border-color: rgba(148,163,184,0.36); color: #e2e8f0; }}
    .soc-tiktok    {{ background: rgba(45,212,191,0.16); border-color: rgba(45,212,191,0.36); color: #5eead4; }}
    .soc-threads   {{ background: rgba(192,132,252,0.16); border-color: rgba(192,132,252,0.36); color: #e9d5ff; }}
    .soc-weibo     {{ background: rgba(251,146,60,0.16); border-color: rgba(251,146,60,0.36); color: #fdba74; }}
    .soc-vk        {{ background: rgba(56,189,248,0.16); border-color: rgba(56,189,248,0.36); color: #7dd3fc; }}
    .soc-telegram  {{ background: rgba(56,189,248,0.16); border-color: rgba(56,189,248,0.36); color: #7dd3fc; }}
    .soc-snapchat  {{ background: rgba(250,204,21,0.16); border-color: rgba(250,204,21,0.36); color: #fde047; }}
    .soc-bluesky   {{ background: rgba(59,130,246,0.16); border-color: rgba(59,130,246,0.36); color: #93c5fd; }}
    .soc-linkedin  {{ background: rgba(14,165,233,0.16); border-color: rgba(14,165,233,0.36); color: #7dd3fc; }}
    .soc-spotify   {{ background: rgba(34,197,94,0.16); border-color: rgba(34,197,94,0.36); color: #86efac; }}
    .soc-website   {{ background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.36); color: #6ee7b7; }}
    .soc-wikidata  {{ background: rgba(100,116,139,0.16); border-color: rgba(100,116,139,0.34); color: #cbd5e1; }}

    .contrib-grid {{
      display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 10px;
      margin-top: 14px;
    }}
    @media (max-width: 680px) {{ .contrib-grid {{ grid-template-columns: repeat(2, 1fr); }} .card-top {{ flex-direction: column; }} }}
    .cstat {{
      background: var(--panel-2); border: 1px solid #222e42; border-radius: 10px;
      padding: 10px 12px; display: flex; flex-direction: column; gap: 2px;
    }}
    .cstat .clbl {{ font-size: 11px; color: var(--muted); font-weight: 600; }}
    .cstat .cval {{ font-size: 20px; font-weight: 700; color: #fff; line-height: 1.2; }}
    .cstat .csub {{ font-size: 11px; color: #64748b; }}
    .cstat.c-mov {{ border-left: 3px solid #38bdf8; }}
    .cstat.c-tv  {{ border-left: 3px solid #a78bfa; }}
    .cstat.c-oth {{ border-left: 3px solid #34d399; }}
    .cstat.c-tot {{ border-left: 3px solid #f59e0b; }}

    .top5-wrap {{
      margin-top: 12px; background: var(--panel-2); border: 1px solid #222e42;
      border-radius: 10px; padding: 11px 14px;
    }}
    .top5-head {{ font-size: 12.5px; font-weight: 700; color: #facc15; margin-bottom: 9px; }}
    .top5-grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px;
    }}
    .top5-card {{
      display: flex; gap: 10px; align-items: center; background: #141c2c;
      border: 1px solid #243044; border-radius: 9px; padding: 8px;
    }}
    .top5-poster, .top5-poster-ph {{
      width: 46px; height: 68px; border-radius: 6px; object-fit: cover; flex-shrink: 0;
      border: 1px solid #303d54; background: #0b0f17;
    }}
    .top5-poster-ph {{ display: flex; align-items: center; justify-content: center; font-size: 18px; }}
    .top5-info {{ min-width: 0; flex: 1; display: flex; flex-direction: column; gap: 4px; }}
    .top5-title {{ font-size: 12.5px; font-weight: 600; color: #f1f5f9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .top5-num {{ color: #facc15; font-weight: 700; }}
    .top5-date {{ font-size: 11.5px; color: #93c5fd; font-weight: 600; }}

    .film-box {{
      margin-top: 12px; background: var(--panel-2); border: 1px solid #222e42;
      border-radius: 10px; padding: 10px 14px;
    }}
    .film-box summary {{
      cursor: pointer; font-size: 13px; font-weight: 600; color: #79c0ff; user-select: none;
    }}
    .film-toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin: 12px 0 8px; }}
    .ftabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .film-search {{
      padding: 6px 10px; border-radius: 7px; background: #0b101b; border: 1px solid #2b384f;
      color: var(--text); font-size: 12px; min-width: 220px; outline: none;
    }}
    .film-search:focus {{ border-color: var(--accent); }}
    .ftab {{
      background: #1a2234; border: 1px solid #2a364d; color: #94a3b8;
      padding: 6px 13px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .ftab:hover {{ color: #e2e8f0; border-color: #3b4c6b; }}
    .ftab.active {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
    .fpanel {{ display: none; max-height: 560px; overflow-y: auto; padding-right: 4px; }}
    .fpanel.active {{ display: block; }}
    .film-row {{
      display: flex; align-items: center; gap: 12px;
      padding: 9px 6px; border-bottom: 1px solid #1c2536;
    }}
    .film-row:last-child {{ border-bottom: none; }}
    .title-poster, .title-poster-ph {{
      width: 48px; height: 70px; border-radius: 6px; flex-shrink: 0;
      object-fit: cover; border: 1px solid #2a364d; background: #161f30;
      transition: transform 0.16s ease, border-color 0.16s ease;
    }}
    .zoomable {{ cursor: zoom-in; }}
    .title-poster.zoomable:hover {{ transform: scale(1.08); border-color: #58a6ff; }}
    .lightbox {{
      display: none; position: fixed; inset: 0; z-index: 9999;
      background: rgba(5, 8, 15, 0.88); backdrop-filter: blur(6px);
      align-items: center; justify-content: center; flex-direction: column; padding: 24px;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 90vw; max-height: 82vh; border-radius: 12px;
      border: 1px solid #334155; box-shadow: 0 24px 64px rgba(0,0,0,0.75);
      background: #0b0f17;
    }}
    .lightbox-cap {{ margin-top: 12px; color: #f1f5f9; font-size: 15px; font-weight: 600; text-align: center; }}
    .lightbox-close {{
      position: fixed; top: 18px; right: 24px; background: #1e293b; color: #fff;
      border: 1px solid #334155; border-radius: 999px; width: 40px; height: 40px;
      font-size: 20px; cursor: pointer; display: flex; align-items: center; justify-content: center;
    }}
    .lightbox-close:hover {{ background: #334155; }}
    .title-poster-ph {{
      display: flex; align-items: center; justify-content: center; font-size: 18px; color: #64748b;
    }}
    .film-body {{ flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }}
    .film-main {{ display: flex; flex-wrap: wrap; align-items: center; gap: 7px; font-size: 13.5px; }}
    .film-title {{ font-weight: 600; color: #f1f5f9; }}
    .film-yr {{
      background: #1d283d; color: #93c5fd; font-size: 11.5px; font-weight: 700;
      padding: 1px 6px; border-radius: 4px;
    }}
    .role-tag {{ padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; }}
    .role-actor {{ background: rgba(56,189,248,0.15); color: #7dd3fc; }}
    .role-director {{ background: rgba(167,139,250,0.16); color: #c4b5fd; }}
    .role-producer {{ background: rgba(52,211,153,0.15); color: #6ee7b7; }}
    .role-writer {{ background: rgba(251,146,60,0.16); color: #fdba74; }}
    .role-other {{ background: #212c40; color: #cbd5e1; }}
    .char {{ color: #94a3b8; font-style: italic; font-size: 12.5px; }}
    .rat {{ color: #facc15; font-weight: 700; font-size: 12px; }}
    .eps {{ color: #94a3b8; font-size: 11.5px; background: #1a2335; padding: 1px 6px; border-radius: 4px; }}
    .row-links {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .mini-lnk {{
      font-size: 11px; font-weight: 600; text-decoration: none; padding: 3px 9px;
      border-radius: 5px; border: 1px solid transparent;
    }}
    .mini-lnk.stream {{ background: rgba(16,185,129,0.18); color: #6ee7b7; border-color: rgba(16,185,129,0.42); }}
    .mini-lnk.stream-imdb {{ background: rgba(20,184,166,0.14); color: #5eead4; border-color: rgba(20,184,166,0.34); }}
    .stream-menu {{ position: relative; display: inline-block; }}
    .stream-menu summary {{
      list-style: none; cursor: pointer; font-size: 11px; font-weight: 600;
      padding: 3px 8px; border-radius: 5px; background: #1e293b; color: #cbd5e1;
      border: 1px solid #334155; user-select: none;
    }}
    .stream-menu summary::-webkit-details-marker {{ display: none; }}
    .stream-menu summary:hover {{ border-color: #58a6ff; color: #fff; }}
    .stream-drop {{
      position: absolute; left: 0; top: calc(100% + 4px); z-index: 50; min-width: 145px;
      background: #0f172a; border: 1px solid #334155; border-radius: 7px; padding: 4px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.6); display: flex; flex-direction: column; gap: 2px;
    }}
    .stream-drop a {{
      color: #5eead4; text-decoration: none; font-size: 11.5px; font-weight: 600;
      padding: 5px 8px; border-radius: 5px; white-space: nowrap;
    }}
    .stream-drop a:hover {{ background: #1e293b; color: #fff; }}
    .mini-lnk.yt-tr {{ background: rgba(239,68,68,0.18); color: #fca5a5; border-color: rgba(239,68,68,0.38); }}
    .mini-lnk.yt-off {{ background: rgba(220,38,38,0.12); color: #f87171; border-color: rgba(220,38,38,0.28); }}
    .mini-lnk.imdb {{ background: rgba(245,197,24,0.14); color: #f5c518; border-color: rgba(245,197,24,0.3); }}
    .mini-lnk.tmdb {{ background: rgba(88,166,255,0.14); color: #79c0ff; border-color: rgba(88,166,255,0.3); }}
    .mini-lnk:hover {{ filter: brightness(1.25); }}
    .film-empty {{ color: var(--muted); font-size: 12.5px; padding: 10px 4px; }}
    .empty {{ color: var(--muted); padding: 24px; text-align: center; background: var(--panel); border-radius: 10px; }}
    .lt-section {{ margin-bottom: 22px; }}
    .prob-toggle {{
      display: inline-flex; align-items: center; gap: 9px; cursor: pointer; user-select: none;
      background: #132236; border: 1px solid #2b3f5c; color: #93c5fd;
      padding: 9px 15px; border-radius: 10px; font-size: 13.5px; font-weight: 600;
      margin-bottom: 12px;
    }}
    .prob-toggle:hover {{ border-color: #58a6ff; color: #fff; }}
    .prob-toggle input {{ width: 16px; height: 16px; accent-color: #3fb950; cursor: pointer; }}
    .lt-list {{ display: flex; flex-direction: column; gap: 12px; }}
    .lt-card {{
      display: flex; gap: 14px; align-items: flex-start; background: var(--panel);
      border: 1px solid #26354d; border-radius: 13px; padding: 14px;
    }}
    .lt-card.lt-best {{
      background: linear-gradient(135deg, #132236 0%, #131926 100%);
      border: 1px solid rgba(63,185,80,0.55); box-shadow: 0 8px 28px rgba(16,185,129,0.12);
    }}
    .lt-poster, .lt-poster-ph {{
      width: 68px; height: 100px; border-radius: 8px; object-fit: cover; flex-shrink: 0;
      border: 1px solid #303d54; background: #0b0f17;
    }}
    .lt-poster-ph {{ display: flex; align-items: center; justify-content: center; font-size: 24px; }}
    .lt-body {{ flex: 1; min-width: 0; }}
    .lt-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
    .lt-rank {{ background: #1f6feb; color: #fff; padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 700; }}
    .lt-title {{ font-size: 17px; font-weight: 700; color: #fff; }}
    .lt-prob {{
      margin-left: auto; background: rgba(63,185,80,0.2); border: 1px solid rgba(63,185,80,0.45);
      color: #56d364; padding: 3px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 700;
    }}
    .lt-cast-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
    .lt-cast-chip {{
      background: #0d1320; border: 1px solid #243044; color: #cbd5e1;
      padding: 3px 9px; border-radius: 6px; font-size: 12px;
    }}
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
        <input id="q" type="text" placeholder="Filter results by name, profession, country, birth year, TMDB/IMDb ID...">
      </div>
    </header>

    {likely_section}

    <section>
      <h2>Matched People ({len(matched)})</h2>
      <div class="grid">{matched_cards}</div>
    </section>

    {unmatched_section}
  </div>
  <div id="posterLightbox" class="lightbox" onclick="if(event.target===this) closeLightbox()">
    <button type="button" class="lightbox-close" onclick="closeLightbox()" title="Close (Esc)">✕</button>
    <img id="lightboxImg" src="" alt="Full Poster">
    <div id="lightboxCap" class="lightbox-cap"></div>
  </div>
  <script>
    function openLightbox(src, cap) {{
      const lb = document.getElementById('posterLightbox');
      document.getElementById('lightboxImg').src = src;
      document.getElementById('lightboxCap').textContent = cap || '';
      lb.classList.add('open');
    }}
    function closeLightbox() {{
      const lb = document.getElementById('posterLightbox');
      lb.classList.remove('open');
      document.getElementById('lightboxImg').src = '';
    }}
    document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeLightbox(); }});
    document.addEventListener('click', e => {{
      const img = e.target.closest('img.zoomable, .thumb-col img');
      if (img) {{
        openLightbox(img.dataset.full || img.src, img.dataset.cap || img.alt || '');
      }}
    }});
    const tp = document.getElementById('toggleProb');
    if (tp) {{
      tp.addEventListener('change', () => {{
        const list = document.getElementById('likelyList');
        if (list) list.style.display = tp.checked ? 'flex' : 'none';
      }});
    }}
    document.getElementById('q').addEventListener('input', function(e) {{
      const v = e.target.value.trim().toLowerCase();
      document.querySelectorAll('.card').forEach(c => {{
        c.style.display = (!v || (c.dataset.search || '').includes(v)) ? '' : 'none';
      }});
    }});
    document.querySelectorAll('.ftab').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const wrap = btn.closest('.film-box');
        wrap.querySelectorAll('.ftab').forEach(b => b.classList.remove('active'));
        wrap.querySelectorAll('.fpanel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        const target = document.getElementById(btn.dataset.tab);
        if (target) target.classList.add('active');
      }});
    }});
    document.querySelectorAll('.film-search').forEach(inp => {{
      inp.addEventListener('input', () => {{
        const q = inp.value.trim().toLowerCase();
        const wrap = inp.closest('.film-box');
        wrap.querySelectorAll('.film-row').forEach(row => {{
          row.style.display = (!q || (row.dataset.fsearch || '').includes(q)) ? '' : 'none';
        }});
      }});
    }});
  </script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
