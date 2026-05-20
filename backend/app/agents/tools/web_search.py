"""通用网络搜索工具。

支持的 provider（在 .env 中通过 WEB_SEARCH_PROVIDER 指定）：
- "auto"  ：自动按可用 key 的优先级选择：bocha > tavily > serper > ddgs > baidu
- "bocha" ：博查 Bochaai（推荐，国内中文最佳；需要 BOCHA_API_KEY；1000 次/月免费）
- "tavily"：Tavily（海外资讯佳；需要 TAVILY_API_KEY；1000 次/月免费）
- "serper"：Serper.dev（Google 代理；需要 SERPER_API_KEY）
- "ddgs"  ：DuckDuckGo（国内基本不可用，仅在能联通时启用）
- "none"  ：禁用，返回空

任何主路径失败时，都会按"auto 兜底链"顺序自动降级，最大化返回结果概率。

返回格式统一：[{"title": str, "url": str, "snippet": str, "source": str}]
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from ...core.config import settings


logger = logging.getLogger(__name__)


_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc
    except Exception:
        return ""


def _ddgs_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    try:
        from ddgs import DDGS  # type: ignore
    except Exception:
        try:
            from duckduckgo_search import DDGS  # type: ignore
        except Exception as e:
            logger.warning("ddgs/duckduckgo_search not installed: %s", e)
            return []

    out: List[Dict[str, Any]] = []
    try:
        with DDGS() as ddgs:
            kwargs: Dict[str, Any] = {"max_results": top_k}
            if settings.SEARCH_REGION:
                kwargs["region"] = settings.SEARCH_REGION
            if settings.SEARCH_TIMELIMIT:
                kwargs["timelimit"] = settings.SEARCH_TIMELIMIT
            results = ddgs.text(query, **kwargs)
            for r in results or []:
                title = r.get("title") or ""
                url = r.get("href") or r.get("url") or ""
                snippet = r.get("body") or r.get("snippet") or ""
                if not title or not url:
                    continue
                out.append({
                    "title": title.strip(),
                    "url": url.strip(),
                    "snippet": snippet.strip(),
                    "source": _domain(url),
                })
                if len(out) >= top_k:
                    break
    except Exception as e:
        logger.warning("ddgs search failed: %s", e)
    return out


# ---------- httpx 直连 DDG HTML（兜底，规避 primp/SSL 问题） ----------

_DDG_HTML_ENDPOINTS = (
    "https://html.duckduckgo.com/html/",
    "https://duckduckgo.com/html/",
)
_BAIDU_ENDPOINT = "https://www.baidu.com/s"


def _normalize_ddg_uddg(url: str) -> str:
    """DDG 的结果链接形如 //duckduckgo.com/l/?uddg=https%3A%2F%2F..., 取 uddg 反编码。"""
    if not url:
        return url
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return unquote(qs["uddg"][0])
    return url


def _httpx_ddg_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    try:
        from bs4 import BeautifulSoup  # type: ignore
    except Exception as e:
        logger.warning("bs4 unavailable, httpx DDG fallback skip: %s", e)
        return []

    last_err: Any = None
    for endpoint in _DDG_HTML_ENDPOINTS:
        try:
            with httpx.Client(timeout=12.0, follow_redirects=True, headers=_BROWSER_HEADERS) as client:
                rsp = client.post(endpoint, data={"q": query, "kl": settings.SEARCH_REGION or "wt-wt"})
                rsp.raise_for_status()
                html = rsp.text
            try:
                soup = BeautifulSoup(html, "lxml")
            except Exception:
                soup = BeautifulSoup(html, "html.parser")
            out: List[Dict[str, Any]] = []
            for r in soup.select("div.result"):
                a = r.select_one("a.result__a")
                if not a:
                    continue
                title = (a.get_text() or "").strip()
                href = _normalize_ddg_uddg(a.get("href") or "")
                snip_el = r.select_one(".result__snippet")
                snippet = (snip_el.get_text(" ", strip=True) if snip_el else "")
                if not href or not title:
                    continue
                out.append({
                    "title": title,
                    "url": href,
                    "snippet": snippet,
                    "source": _domain(href),
                })
                if len(out) >= top_k:
                    break
            if out:
                return out
        except Exception as e:
            last_err = e
            logger.info("httpx DDG endpoint %s failed: %s", endpoint, e)
    if last_err:
        logger.warning("httpx DDG fallback failed: %s", last_err)
    return []


def _baidu_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """最后兜底：百度网页结果。无需 key，但只能拿标题+摘要+跳转链接。"""
    try:
        from bs4 import BeautifulSoup  # type: ignore
    except Exception:
        return []
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=_BROWSER_HEADERS) as client:
            rsp = client.get(_BAIDU_ENDPOINT, params={"wd": query, "rn": top_k})
            rsp.raise_for_status()
            html = rsp.text
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:
            soup = BeautifulSoup(html, "html.parser")
        out: List[Dict[str, Any]] = []
        for r in soup.select("div.result, div.c-container, div.result-op"):
            a = r.select_one("h3 a")
            if not a:
                continue
            title = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
            href = a.get("href", "")
            snip_el = r.select_one(".content-right_2s-H4, .c-abstract, .c-span9")
            snippet = (snip_el.get_text(" ", strip=True) if snip_el else "")
            if not title or not href:
                continue
            out.append({
                "title": title,
                "url": href,
                "snippet": snippet,
                "source": _domain(href) or "baidu.com",
            })
            if len(out) >= top_k:
                break
        return out
    except Exception as e:
        logger.warning("baidu search failed: %s", e)
        return []


def _tavily_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    if not settings.TAVILY_API_KEY:
        return []
    try:
        with httpx.Client(timeout=15.0) as client:
            rsp = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": settings.TAVILY_API_KEY,
                    "query": query,
                    "max_results": top_k,
                    "topic": "general",
                    "search_depth": "basic",
                    "include_answer": False,
                },
            )
            rsp.raise_for_status()
            data = rsp.json() or {}
        out: List[Dict[str, Any]] = []
        for r in (data.get("results") or [])[:top_k]:
            url = r.get("url", "")
            out.append({
                "title": (r.get("title") or "").strip(),
                "url": url.strip(),
                "snippet": (r.get("content") or "").strip(),
                "source": _domain(url),
            })
        return out
    except Exception as e:
        logger.warning("tavily search failed: %s", e)
        return []


# ---------- 博查 Bochaai（国内推荐，原生中文 + LLM 友好） ----------

def _bocha_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """https://api.bochaai.com/v1/web-search

    免费额度：1000 次/月（足够普通试用）。注册：https://open.bochaai.com/
    返回示例（核心结构）：
      data.webPages.value[].name / url / snippet / siteName / dateLastCrawled
    """
    if not settings.BOCHA_API_KEY:
        return []
    try:
        with httpx.Client(timeout=15.0) as client:
            rsp = client.post(
                "https://api.bochaai.com/v1/web-search",
                headers={
                    "Authorization": f"Bearer {settings.BOCHA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "summary": True,
                    "count": int(top_k),
                    "freshness": _bocha_freshness(),
                },
            )
            rsp.raise_for_status()
            payload = rsp.json() or {}
        # 标准响应: { code: 200, data: { webPages: { value: [...] } } }
        data = payload.get("data") or {}
        # 部分版本响应直接 web_pages.value
        web_pages = data.get("webPages") or data.get("web_pages") or {}
        items = web_pages.get("value") or []
        out: List[Dict[str, Any]] = []
        for r in items[:top_k]:
            url = r.get("url") or r.get("link") or ""
            title = r.get("name") or r.get("title") or ""
            snippet = r.get("snippet") or r.get("summary") or ""
            site = r.get("siteName") or _domain(url)
            if not url or not title:
                continue
            out.append({
                "title": str(title).strip(),
                "url": str(url).strip(),
                "snippet": str(snippet).strip(),
                "source": str(site).strip() or _domain(url),
            })
        return out
    except Exception as e:
        logger.warning("bocha search failed: %s", e)
        return []


def _bocha_freshness() -> str:
    """把 SEARCH_TIMELIMIT(d/w/m/y) 翻译成 Bocha 的 freshness 取值。"""
    m = (settings.SEARCH_TIMELIMIT or "").lower()
    return {
        "d": "oneDay",
        "w": "oneWeek",
        "m": "oneMonth",
        "y": "oneYear",
    }.get(m, "noLimit")


# ---------- Serper.dev（Google 代理，备选） ----------

def _serper_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """https://serper.dev/   POST https://google.serper.dev/search
    返回 organic[].title/link/snippet
    """
    if not settings.SERPER_API_KEY:
        return []
    try:
        with httpx.Client(timeout=15.0) as client:
            rsp = client.post(
                "https://google.serper.dev/search",
                headers={
                    "X-API-KEY": settings.SERPER_API_KEY,
                    "Content-Type": "application/json",
                },
                json={
                    "q": query,
                    "num": int(top_k),
                    # gl=cn, hl=zh-cn 让结果更中文化
                    "gl": "cn",
                    "hl": "zh-cn",
                },
            )
            rsp.raise_for_status()
            data = rsp.json() or {}
        out: List[Dict[str, Any]] = []
        for r in (data.get("organic") or [])[:top_k]:
            url = r.get("link", "")
            out.append({
                "title": (r.get("title") or "").strip(),
                "url": url.strip(),
                "snippet": (r.get("snippet") or "").strip(),
                "source": _domain(url),
            })
        return out
    except Exception as e:
        logger.warning("serper search failed: %s", e)
        return []


# ---------- 统一入口 ----------

def _resolve_chain() -> List[str]:
    """根据 .env 配置生成实际执行的 provider 链。"""
    provider = (settings.WEB_SEARCH_PROVIDER or "auto").lower().strip()
    if provider == "none":
        return []
    if provider == "auto":
        chain: List[str] = []
        if settings.BOCHA_API_KEY:
            chain.append("bocha")
        if settings.TAVILY_API_KEY:
            chain.append("tavily")
        if settings.SERPER_API_KEY:
            chain.append("serper")
        # ddgs / baidu 总是放在最后兜底（即使无 key 也能尝试）
        chain += ["ddgs", "ddg_html", "baidu"]
        return chain
    # 指定单一 provider 时，仍然把其他源作为最终兜底，避免完全没结果
    base = [provider]
    fallback = ["bocha", "tavily", "serper", "ddgs", "ddg_html", "baidu"]
    for f in fallback:
        if f not in base:
            base.append(f)
    return base


def has_any_provider() -> bool:
    """供 PolicyResearchAgent 探针判断：是否有任何可用的搜索源。"""
    chain = _resolve_chain()
    if not chain:
        return False
    # 至少有一个商业 key，或允许 ddgs/baidu 兜底
    return any(p in chain for p in ("bocha", "tavily", "serper", "ddgs", "ddg_html", "baidu"))


_PROVIDER_FUNCS = {
    "bocha": _bocha_search,
    "tavily": _tavily_search,
    "serper": _serper_search,
    "ddgs": _ddgs_search,
    "ddg_html": _httpx_ddg_search,
    "baidu": _baidu_search,
}


def web_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """统一入口，按 _resolve_chain() 顺序逐一尝试，返回第一个非空结果。

    日志会标注实际命中的 provider，便于排查。
    """
    if not query or not query.strip():
        return []
    chain = _resolve_chain()
    if not chain:
        logger.info("web_search disabled (provider=none)")
        return []

    last_provider = None
    for name in chain:
        fn = _PROVIDER_FUNCS.get(name)
        if not fn:
            continue
        # 商业 API 没配 key 直接跳过（避免日志刷屏）
        if name == "bocha" and not settings.BOCHA_API_KEY:
            continue
        if name == "tavily" and not settings.TAVILY_API_KEY:
            continue
        if name == "serper" and not settings.SERPER_API_KEY:
            continue

        last_provider = name
        try:
            hits = fn(query, top_k=top_k)
        except Exception as e:
            logger.warning("provider %s raised: %s", name, e)
            hits = []
        if hits:
            logger.info("web_search hit via %s (n=%d): %s", name, len(hits), query[:60])
            return hits

    logger.warning(
        "web_search exhausted all providers (last=%s, chain=%s) for: %s",
        last_provider, chain, query[:80],
    )
    return []
