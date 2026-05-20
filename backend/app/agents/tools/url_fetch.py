"""URL 抓取工具：抓取页面 → 抽取主体文本（去掉脚本、样式、导航等）。"""
from __future__ import annotations

import logging
import re
from typing import Dict, Optional

import httpx


logger = logging.getLogger(__name__)


_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


def _strip_html(html: str, max_chars: int = 4500) -> str:
    """优先用 bs4，失败时回退正则。"""
    try:
        from bs4 import BeautifulSoup  # type: ignore
        soup = BeautifulSoup(html, "lxml") if "lxml" in _detect_parsers() else BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
    except Exception:
        text = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.I)
        text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
        text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text[:max_chars].strip()


def _detect_parsers():
    try:
        import lxml  # noqa
        return {"lxml"}
    except Exception:
        return set()


def fetch_url(url: str, *, max_chars: int = 4500, timeout: float = 12.0) -> Dict[str, str]:
    """返回 {"url", "title", "text", "error"?}。失败返回带 error 字段。"""
    if not url:
        return {"url": url, "title": "", "text": "", "error": "url 为空"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=_DEFAULT_HEADERS) as client:
            r = client.get(url)
            r.raise_for_status()
            ct = (r.headers.get("content-type") or "").lower()
            if "text" not in ct and "html" not in ct:
                return {"url": url, "title": "", "text": "", "error": f"非文本内容（{ct}）"}
            html = r.text
    except Exception as e:
        return {"url": url, "title": "", "text": "", "error": f"抓取失败：{e}"}

    title = ""
    m = re.search(r"<title[^>]*>([\s\S]*?)</title>", html, flags=re.I)
    if m:
        title = re.sub(r"\s+", " ", m.group(1)).strip()[:120]

    text = _strip_html(html, max_chars=max_chars)
    return {"url": url, "title": title, "text": text}
