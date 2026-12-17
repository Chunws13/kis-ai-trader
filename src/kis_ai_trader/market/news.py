from __future__ import annotations

import logging
import urllib.parse
import xml.etree.ElementTree as ET

import httpx

from kis_ai_trader.models import Market, NewsItem

logger = logging.getLogger(__name__)


class NewsFetcher:
    """Zero-API-key news fetcher backed by Google News / Yahoo Finance RSS feeds."""

    def __init__(self, timeout: float = 8.0) -> None:
        self.timeout = timeout

    def fetch_stock_news(
        self,
        market: Market,
        symbol: str,
        name: str = "",
        limit: int = 5,
    ) -> list[NewsItem]:
        urls = self._build_feed_urls(market, symbol, name)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; kis-ai-trader/0.1)"}
        for url in urls:
            try:
                with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
                    resp.raise_for_status()
                items = self._parse_rss(resp.text, limit=limit)
                if items:
                    return items
            except Exception as exc:
                logger.debug("News RSS fetch failed (%s): %s", url, exc)
        return []

    def _build_feed_urls(self, market: Market, symbol: str, name: str) -> list[str]:
        sym = symbol.strip().upper()
        if market == Market.KR:
            query = f"{name} 주식" if name and name != sym else f"{sym} 주가"
            encoded = urllib.parse.quote(query)
            return [
                f"https://news.google.com/rss/search?q={encoded}&hl=ko&gl=KR&ceid=KR:ko",
            ]
        query = f"{sym} {name} stock" if name and name.upper() != sym else f"{sym} stock"
        encoded = urllib.parse.quote(query)
        return [
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(sym)}&region=US&lang=en-US",
            f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en",
        ]

    def _parse_rss(self, xml_text: str, limit: int = 5) -> list[NewsItem]:
        root = ET.fromstring(xml_text)
        items: list[NewsItem] = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            if not title:
                continue
            source_el = item.find("source")
            source = (source_el.text or "").strip() if source_el is not None else ""
            published = (item.findtext("pubDate") or "").strip()
            link = (item.findtext("link") or "").strip()
            items.append(
                NewsItem(
                    title=title,
                    source=source,
                    published=published,
                    link=link,
                )
            )
        return items
