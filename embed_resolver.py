"""
embed_resolver.py — Resolve Direct HLS (.m3u8) / MP4 Stream URLs + Required Headers from Embed URLs

Extracts fresh same-IP stream URLs (so IP/ASN-locked signed .m3u8 tokens work on both
Desktop and GitHub Actions runners!):
  1. If a companion server script defining `extract_unified()` exists in the same folder,
     reuses it automatically (compatible with hosterstreamget.py).
  2. Built-in standalone extractor: fetches embed HTML via cloudscraper/requests, unpacks
     Dean Edwards JS packer (`eval(function(p,a,c,k,e,d)...)`), decodes escaped/base64 URLs,
     finds `.m3u8` / `.mp4` links, and verifies the stream serves `#EXTM3U` or `ftyp` with
     the required `Referer` + `User-Agent` headers.
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

log = logging.getLogger("entface.embed")

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Fallback residential proxies (ONLY used if direct GitHub/local IP is blocked)
PROXY_USER = "ygxmhkcc"
PROXY_PASS = "n3batopqanpg"
PROXY_HOSTS = [
    "45.38.107.97:6014",
    "38.154.185.97:6370",
    "198.46.161.42:5092",
    "64.137.10.153:5803",
    "104.164.49.38:7693",
    "23.26.71.145:5628",
    "104.239.107.47:5699",
    "23.229.19.94:8689",
    "2.57.20.2:6983",
    "198.154.89.151:6242",
]


def _get_proxy_urls() -> list[str]:
    return [f"http://{PROXY_USER}:{PROXY_PASS}@{h}" for h in PROXY_HOSTS]


def _unpack_packer(html_text: str) -> str:
    """Unpacks Dean Edwards `eval(function(p,a,c,k,e,d){...})` packed JavaScript blocks."""
    out_chunks: list[str] = []
    pattern = re.compile(
        r"eval\(function\(p,a,c,k,e,[dr]\)\{.*?\}\('(.*?)',\s*(\d+),\s*(\d+),\s*'([^']+)'\.split\('\|'\)",
        re.DOTALL,
    )

    def _to_base(num: int, base: int) -> str:
        chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if num == 0:
            return "0"
        res = ""
        while num > 0:
            res = chars[num % base] + res
            num //= base
        return res

    for m in pattern.finditer(html_text):
        payload, base_s, count_s, sym_s = m.group(1), m.group(2), m.group(3), m.group(4)
        try:
            base = int(base_s)
            count = int(count_s)
            symtab = sym_s.split("|")
            lookup: dict[str, str] = {}
            for i in range(count - 1, -1, -1):
                key = _to_base(i, base) if base <= 62 else str(i)
                val = symtab[i] if i < len(symtab) and symtab[i] else key
                lookup[key] = val
            unpacked = re.sub(r"\b\w+\b", lambda tok: lookup.get(tok.group(0), tok.group(0)), payload)
            out_chunks.append(unpacked)
        except Exception:
            continue
    return "\n".join(out_chunks)


def _decode_b64_candidates(text: str) -> str:
    """Decodes inline base64 strings that contain http/m3u8/mp4 URLs (used by voe.sx, etc.)."""
    decoded_parts: list[str] = []
    for m in re.finditer(r"""['"]([A-Za-z0-9+/=]{32,400})['"]""", text):
        blob = m.group(1)
        try:
            raw = base64.b64decode(blob + "===").decode("utf-8", errors="ignore")
            if "http" in raw and (".m3u8" in raw or ".mp4" in raw):
                decoded_parts.append(raw)
        except Exception:
            continue
    return "\n".join(decoded_parts)


def _build_session(proxy_url: str | None = None) -> requests.Session:
    try:
        import cloudscraper  # type: ignore

        sess = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "windows", "mobile": False})
    except Exception:
        sess = requests.Session()
    sess.headers.update({
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    if proxy_url:
        sess.proxies.update({"http": proxy_url, "https": proxy_url})
    return sess


def verify_stream(stream_url: str, headers: dict[str, str], session: requests.Session | None = None) -> str | None:
    """Requests the first 2 KB of stream_url and returns 'hls', 'mp4', or None."""
    sess = session or requests.Session()
    req_headers = {**headers, "Range": "bytes=0-2047"}
    try:
        with sess.get(stream_url, headers=req_headers, stream=True, timeout=(10, 20)) as r:
            if r.status_code not in (200, 206):
                return None
            head = next(r.iter_content(2048), b"")
    except Exception:
        return None
    if head.lstrip(b"\xef\xbb\xbf \r\n").startswith(b"#EXTM3U"):
        return "hls"
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "mp4"
    return None


def _try_companion_server(embed_url: str) -> dict[str, Any] | None:
    """If a companion server script defining `extract_unified(` exists alongside this file, use it."""
    here = Path(__file__).resolve().parent
    me = Path(__file__).resolve()
    for p in sorted(here.glob("*.py")):
        if p.resolve() == me:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "def extract_unified(" not in txt:
            continue
        try:
            spec = importlib.util.spec_from_file_location("hoster_server", p)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            res = mod.extract_unified(embed_url, "")
            if isinstance(res, dict) and res.get("raw_stream_url"):
                headers = dict(res.get("required_headers") or {"User-Agent": UA})
                kind = verify_stream(res["raw_stream_url"], headers)
                if kind:
                    return {
                        "stream_url": res["raw_stream_url"],
                        "type": kind,
                        "headers": headers,
                        "provider": res.get("provider", "companion"),
                    }
        except Exception as exc:
            log.warning("Companion server extractor failed (%s); falling back to built-in resolver.", exc)
    return None


def _extract_streamtape(html_text: str, page_url: str, headers: dict[str, str], sess: requests.Session) -> dict[str, Any] | None:
    """
    Extracts direct MP4 URL from Streamtape and all its mirror domains (streamtape.com, advtpe.com, etc.)
    by evaluating the `getElementById('botlink'|'robotlink'|'ideoolink').innerHTML = ...substring(n)` assignments.
    """
    if "get_video?" not in html_text:
        return None
    # Match assignments like: getElementById('robotlink').innerHTML = '//advt' + ('xcdpe.com/get_video?...').substring(2).substring(1);
    pat = re.compile(
        r"""getElementById\(\s*['"](?:botlink|robotlink|norobotlink|ideoolink)['"]\s*\)\.innerHTML\s*=\s*([^;]+);""",
        re.IGNORECASE,
    )
    candidates: list[str] = []
    for m in pat.finditer(html_text):
        expr = m.group(1)
        # Split top-level '+' concatenation parts
        parts = [p.strip() for p in expr.split("+")]
        built = ""
        for part in parts:
            # Handle ('string').substring(a).substring(b)...
            sm = re.match(r"""^\(?\s*['"]([^'"]*)['"]\s*\)?((?:\.substring\(\d+\))*)$""", part)
            if sm:
                val = sm.group(1)
                for sub_n in re.findall(r"\.substring\((\d+)\)", sm.group(2)):
                    val = val[int(sub_n):]
                built += val
        if "get_video?" in built:
            if built.startswith("//"):
                url = "https:" + built
            elif built.startswith("/"):
                url = "https:/" + built if not built.startswith("//") else "https:" + built
            elif not built.startswith("http"):
                url = urljoin(page_url, built)
            else:
                url = built
            if "stream=1" not in url:
                url = url + ("&stream=1" if "?" in url else "?stream=1")
            if url not in candidates:
                candidates.append(url)

    # Prefer last assignments (botlink / robotlink overwrite earlier decoys)
    for url in reversed(candidates):
        kind = verify_stream(url, headers, session=sess)
        if kind:
            log.info("Resolved Streamtape embed -> %s stream (%s)", kind.upper(), url[:90])
            return {
                "stream_url": url,
                "type": kind,
                "headers": headers,
                "provider": "streamtape",
            }
    return None


def _resolve_once(embed_url: str, proxy_url: str | None = None) -> dict[str, Any] | None:
    sess = _build_session(proxy_url=proxy_url)
    try:
        r = sess.get(embed_url, timeout=(10, 20), allow_redirects=True)
        r.raise_for_status()
    except Exception as exc:
        route = "direct IP" if not proxy_url else proxy_url.split("@")[-1]
        log.warning("Embed page fetch failed via %s for %s (%s)", route, embed_url, exc)
        return None

    html_text = r.text
    redir = re.search(r"""window\.location\.href\s*=\s*['"](https?://[^'"]+)['"]""", html_text)
    if redir and redir.group(1) != r.url:
        try:
            r2 = sess.get(redir.group(1), headers={"Referer": r.url}, timeout=(10, 20), allow_redirects=True)
            if r2.status_code == 200:
                r = r2
                html_text = r2.text
        except Exception:
            pass

    page = urlparse(r.url)
    origin = f"{page.scheme}://{page.netloc}"
    headers = {
        "User-Agent": UA,
        "Referer": f"{origin}/",
        "Origin": origin,
    }

    st_res = _extract_streamtape(html_text, r.url, headers, sess)
    if st_res is not None:
        st_res["proxy_url"] = proxy_url
        return st_res

    combined = (
        html_text
        + "\n"
        + _unpack_packer(html_text)
        + "\n"
        + _decode_b64_candidates(html_text)
    ).replace("\\/", "/")

    found = re.findall(
        r"""["'](\s*(?:https?:)?//?[^"'\s<>]+?\.(?:m3u8|mp4)(?:\?[^"'\s<>]*)?)["']""",
        combined,
        re.IGNORECASE,
    )
    found += re.findall(
        r"""(https?://[^\s"'<>\\]+?\.(?:m3u8|mp4)(?:\?[^\s"'<>\\]*)?)""",
        combined,
        re.IGNORECASE,
    )
    links = sorted(
        {urljoin(r.url, u.strip()) for u in found if u.strip()},
        key=lambda u: ".m3u8" not in u.lower(),
    )

    for link in links:
        kind = verify_stream(link, headers, session=sess)
        if kind:
            route = "direct IP" if not proxy_url else proxy_url.split("@")[-1]
            log.info("Resolved embed URL via %s -> %s stream (%s)", route, kind.upper(), link[:90])
            return {
                "stream_url": link,
                "type": kind,
                "headers": headers,
                "provider": page.netloc,
                "proxy_url": proxy_url,
            }

    return None


def resolve_embed_stream(embed_url: str) -> dict[str, Any] | None:
    """
    Resolves an embed URL into a verified direct HLS (.m3u8) or MP4 stream URL + required headers.
    Tries direct GitHub/local IP FIRST; if blocked or failed, automatically falls back through
    the residential proxy list and returns `proxy_url` so the stream downloads via that same IP.
    """
    comp = _try_companion_server(embed_url)
    if comp is not None:
        return comp

    # 1) Try direct IP first (GitHub runner / local PC)
    direct = _resolve_once(embed_url, proxy_url=None)
    if direct is not None:
        return direct

    # 2) Direct IP blocked/failed -> rotate through residential proxies
    log.info("Direct IP blocked or failed for %s; trying residential proxy fallback...", embed_url)
    for proxy_url in _get_proxy_urls():
        res = _resolve_once(embed_url, proxy_url=proxy_url)
        if res is not None:
            return res

    return None
