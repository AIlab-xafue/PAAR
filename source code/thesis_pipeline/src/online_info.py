from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


API_URL = "https://search-api-web.eastmoney.com/search/jsonp"
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://so.eastmoney.com/",
    "Accept": "*/*",
}
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
JSONP_RE = re.compile(r"^[^(]*\(\s*(\{.*\})\s*\)\s*;?\s*$", flags=re.S)

POSITIVE_PATTERNS = [
    "同比增长",
    "增长",
    "预增",
    "扭亏",
    "超预期",
    "回暖",
    "景气",
    "易涨难跌",
    "涨价",
    "提价",
    "投产",
    "投料试车",
    "达产",
    "签约",
    "中标",
    "回购",
    "增持",
    "获批",
    "需求旺盛",
    "满产",
]
NEGATIVE_PATTERNS = [
    "同比下降",
    "下降",
    "预减",
    "亏损",
    "承压",
    "走低",
    "回落",
    "波动较大",
    "处罚",
    "问询",
    "诉讼",
    "风险",
    "终止",
    "停牌",
    "减持",
    "违约",
    "下滑",
    "减产",
    "不及预期",
    "拖累",
]
THEME_PATTERNS = {
    "业绩": ["业绩", "净利润", "营收", "三季报", "半年报", "年报", "业绩预告"],
    "产品价格": ["价格", "涨价", "跌价", "报价", "易涨难跌", "回暖", "承压"],
    "项目投产": ["投产", "投料试车", "产能", "扩产", "项目", "达产"],
    "订单合同": ["订单", "合同", "签约", "中标"],
    "资本运作": ["回购", "增持", "减持", "重组", "收购", "股权"],
    "监管风险": ["处罚", "问询", "诉讼", "风险", "停牌", "终止", "违约"],
    "行业景气": ["需求", "供需", "景气", "库存", "周期", "市场走势"],
}
GENERIC_REFERENCE_PATTERNS = [
    "每经早参",
    "早参",
    "早知道",
    "收盘",
    "复盘",
    "机构调研股名单",
    "今日投资参考",
    "盘前",
    "要闻精选",
    "热点追踪",
    "盘中播报",
    "市场快讯",
]


@dataclass(frozen=True)
class QueryPlan:
    query: str
    sort: str
    page_limit: int
    page_size: int


def parse_jsonp(text: str) -> Dict[str, object]:
    match = JSONP_RE.match(text.strip())
    if match:
        return json.loads(match.group(1))
    return json.loads(text)


def clean_text(value: object) -> str:
    text = str(value or "")
    text = html.unescape(TAG_RE.sub(" ", text))
    text = SPACE_RE.sub(" ", text).strip()
    return text


def parse_news_datetime(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def dedupe_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for value in values:
        value = value.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def score_headline(text: str) -> float:
    score = 0.0
    lowered = text.lower()
    for pattern in POSITIVE_PATTERNS:
        if pattern in text:
            score += 1.0
    for pattern in NEGATIVE_PATTERNS:
        if pattern in text:
            score -= 1.0
    if "同比" in text and "增长" in text:
        score += 0.5
    if "同比" in text and "下降" in text:
        score -= 0.5
    if "improve" in lowered:
        score += 0.5
    return score


def classify_bias(scores: Sequence[float]) -> str:
    if not scores:
        return "none"
    avg_score = sum(scores) / len(scores)
    positive_count = sum(score > 0.0 for score in scores)
    negative_count = sum(score < 0.0 for score in scores)
    if positive_count and negative_count:
        if abs(avg_score) < 0.35:
            return "mixed"
        return "positive" if avg_score > 0 else "negative"
    if avg_score >= 0.35 or positive_count >= 2:
        return "positive"
    if avg_score <= -0.35 or negative_count >= 2:
        return "negative"
    return "neutral"


def extract_themes(items: Sequence[Dict[str, object]]) -> List[str]:
    counts = {theme: 0 for theme in THEME_PATTERNS}
    for item in items:
        text = f"{item.get('title', '')} {item.get('content', '')}"
        for theme, keywords in THEME_PATTERNS.items():
            if any(keyword in text for keyword in keywords):
                counts[theme] += 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return [theme for theme, count in ranked if count > 0][:3]


def clean_industry_terms(industry_group: str, industry_keywords: str) -> List[str]:
    terms: List[str] = []
    group_name = industry_group.split("_", 1)[-1].strip()
    if group_name:
        terms.append(group_name)
    for term in str(industry_keywords or "").split("|"):
        term = term.strip()
        if len(term) >= 2:
            terms.append(term)
    return dedupe_preserve_order(terms)[:4]


def build_stock_anchor_terms(stock_name: str, stock_id: str) -> List[str]:
    terms = [str(stock_name or "").strip(), str(stock_id or "").split(".", 1)[0].strip()]
    alias = re.sub(r"[ABH]$", "", str(stock_name or "").strip(), flags=re.I)
    if alias and alias != str(stock_name or "").strip() and len(alias) >= 2:
        terms.append(alias)
    return dedupe_preserve_order(terms)


def _count_term_hits(text: str, terms: Sequence[str]) -> int:
    return sum(1 for term in terms if term and term in text)


def assess_relevance(
    *,
    title: str,
    content: str,
    anchor_terms: Sequence[str],
    days_gap: int,
    sentiment_score: float,
    scope: str,
) -> Dict[str, object]:
    title_hits = _count_term_hits(title, anchor_terms)
    content_hits = _count_term_hits(content, anchor_terms)
    direct_hits = title_hits + content_hits
    generic_hint = any(pattern in title for pattern in GENERIC_REFERENCE_PATTERNS)
    freshness = max(0, 6 - days_gap)

    if scope == "stock":
        score = title_hits * 8.0 + content_hits * 4.0 + freshness * 1.4 + abs(sentiment_score)
        if title_hits > 0:
            score += 2.0
        if direct_hits <= 0:
            score -= 6.0
        if generic_hint and direct_hits <= 0:
            score -= 2.0
        is_primary = (title_hits > 0 or content_hits >= 2) and score >= 6.0
        if not is_primary:
            label = "low"
        elif title_hits > 0 and score >= 12.0:
            label = "high"
        elif score >= 6.0:
            label = "medium"
    else:
        score = title_hits * 5.0 + content_hits * 2.5 + freshness * 1.1 + abs(sentiment_score) * 0.5
        if title_hits > 0:
            score += 1.0
        is_primary = direct_hits > 0 and score >= 3.5
        if direct_hits > 0 and title_hits > 0 and score >= 7.0:
            label = "high"
        elif direct_hits > 0 and score >= 3.5:
            label = "medium"
        else:
            label = "low"

    return {
        "title_hits": title_hits,
        "content_hits": content_hits,
        "direct_hits": direct_hits,
        "generic_hint": generic_hint,
        "score": round(score, 4),
        "is_primary": bool(is_primary),
        "label": label,
    }


class EastmoneyNewsSearcher:
    def __init__(self, cache_dir: Path, timeout: float = 20.0) -> None:
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, payload: Dict[str, object]) -> Path:
        digest = hashlib.sha1(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _request_page(
        self,
        query: str,
        sort: str,
        page_index: int,
        page_size: int,
        search_scope: str = "default",
        content_type: str = "cmsArticleWebOld",
    ) -> Dict[str, object]:
        cache_key = {
            "query": query,
            "sort": sort,
            "page_index": page_index,
            "page_size": page_size,
            "search_scope": search_scope,
            "content_type": content_type,
        }
        cache_path = self._cache_path(cache_key)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        param = {
            "uid": "",
            "keyword": query,
            "type": [content_type],
            "client": "web",
            "clientVersion": "curr",
            "clientType": "web",
            "param": {
                content_type: {
                    "searchScope": search_scope,
                    "sort": sort,
                    "pageIndex": page_index,
                    "pageSize": page_size,
                    "preTag": "<em>",
                    "postTag": "</em>",
                }
            },
        }
        qs = urllib.parse.urlencode(
            {
                "cb": f"jQuery1123_{int(time.time() * 1000)}",
                "param": json.dumps(param, ensure_ascii=False),
                "_": str(int(time.time() * 1000)),
            }
        )
        request = urllib.request.Request(f"{API_URL}?{qs}", headers=DEFAULT_HEADERS)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
        parsed = parse_jsonp(text)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)
        return parsed

    def _normalize_items(
        self,
        data: Dict[str, object],
        query: str,
        sort: str,
        anchor_terms: Sequence[str],
        target_date: date,
        scope: str,
    ) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        items = data.get("result", {}).get("cmsArticleWebOld", [])
        if not isinstance(items, list):
            return rows
        for raw in items:
            if not isinstance(raw, dict):
                continue
            publish_dt = parse_news_datetime(raw.get("date"))
            if publish_dt is None:
                continue
            title = clean_text(raw.get("title", ""))
            content = clean_text(raw.get("content", ""))
            source = clean_text(raw.get("mediaName", ""))
            url = clean_text(raw.get("url", ""))
            merged_text = f"{title} {content}".strip()
            sentiment_score = round(score_headline(merged_text), 4)
            days_gap = abs((publish_dt.date() - target_date).days)
            relevance = assess_relevance(
                title=title,
                content=content,
                anchor_terms=anchor_terms,
                days_gap=days_gap,
                sentiment_score=sentiment_score,
                scope=scope,
            )
            rank_score = float(relevance["score"])
            rows.append(
                {
                    "date": publish_dt.strftime("%Y-%m-%d"),
                    "datetime": publish_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "timestamp": int(publish_dt.timestamp()),
                    "title": title,
                    "content": content,
                    "source": source,
                    "url": url,
                    "query": query,
                    "sort": sort,
                    "sentiment_score": sentiment_score,
                    "title_anchor_hits": int(relevance["title_hits"]),
                    "content_anchor_hits": int(relevance["content_hits"]),
                    "anchor_hits": int(relevance["direct_hits"]),
                    "relevance_label": str(relevance["label"]),
                    "is_primary_relevant": bool(relevance["is_primary"]),
                    "rank_score": round(rank_score, 4),
                    "relevance_score": round(float(relevance["score"]), 4),
                }
            )
        return rows

    def collect_window_items(
        self,
        plans: Sequence[QueryPlan],
        target_date: date,
        window_days: int,
        anchor_terms: Sequence[str],
        max_items: int,
        scope: str,
        max_reference_items: int = 0,
    ) -> Dict[str, object]:
        window_start = target_date - timedelta(days=window_days)
        deduped: Dict[str, Dict[str, object]] = {}
        reference_deduped: Dict[str, Dict[str, object]] = {}
        errors: List[str] = []

        for plan in plans:
            if len(deduped) >= max_items * 3 and len(reference_deduped) >= max(0, max_reference_items * 2):
                break
            for page_index in range(1, plan.page_limit + 1):
                try:
                    data = self._request_page(
                        query=plan.query,
                        sort=plan.sort,
                        page_index=page_index,
                        page_size=plan.page_size,
                    )
                except Exception as exc:
                    errors.append(f"{plan.query}#{page_index}: {exc}")
                    break

                normalized = self._normalize_items(
                    data=data,
                    query=plan.query,
                    sort=plan.sort,
                    anchor_terms=anchor_terms,
                    target_date=target_date,
                    scope=scope,
                )
                if not normalized:
                    break

                oldest_date = min(item["date"] for item in normalized)
                for item in normalized:
                    item_date = datetime.strptime(str(item["date"]), "%Y-%m-%d").date()
                    if item_date < window_start or item_date > target_date:
                        continue
                    dedupe_key = str(item["url"] or f"{item['datetime']}|{item['title']}")
                    if bool(item.get("is_primary_relevant")):
                        reference_deduped.pop(dedupe_key, None)
                        existing = deduped.get(dedupe_key)
                        if existing is None or float(item["relevance_score"]) > float(existing["relevance_score"]):
                            deduped[dedupe_key] = item
                    elif max_reference_items > 0 and dedupe_key not in deduped:
                        existing = reference_deduped.get(dedupe_key)
                        if existing is None or float(item["rank_score"]) > float(existing["rank_score"]):
                            reference_deduped[dedupe_key] = item

                if plan.sort == "time" and oldest_date < window_start.strftime("%Y-%m-%d"):
                    break

        items = sorted(
            deduped.values(),
            key=lambda item: (
                -float(item.get("relevance_score", 0.0)),
                -float(item["rank_score"]),
                -int(item.get("timestamp", 0)),
                str(item["title"]),
            ),
        )[:max_items]
        reference_items = sorted(
            reference_deduped.values(),
            key=lambda item: (
                -float(item.get("rank_score", 0.0)),
                -int(item.get("timestamp", 0)),
                str(item["title"]),
            ),
        )[:max_reference_items]
        scores = [float(item["sentiment_score"]) for item in items]
        return {
            "window_start": window_start.strftime("%Y-%m-%d"),
            "window_end": target_date.strftime("%Y-%m-%d"),
            "count": len(items),
            "reference_count": len(reference_items),
            "bias": classify_bias(scores),
            "avg_sentiment_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "top_themes": extract_themes(items),
            "items": items,
            "reference_items": reference_items,
            "errors": errors[:5],
        }

    def build_context(
        self,
        stock_id: str,
        stock_name: str,
        trade_date: str,
        industry_group: str,
        industry_keywords: str,
        stock_window_days: int = 3,
        industry_window_days: int = 5,
        max_stock_items: int = 4,
        max_industry_items: int = 3,
    ) -> Dict[str, object]:
        target_date = datetime.strptime(trade_date, "%Y-%m-%d").date()
        code6 = stock_id.split(".", 1)[0]
        month_token = target_date.strftime("%Y-%m")
        date_token = target_date.strftime("%Y-%m-%d")

        stock_anchor_terms = build_stock_anchor_terms(stock_name=stock_name, stock_id=stock_id)
        stock_plans = [
            QueryPlan(query=f"{stock_name} {date_token}", sort="score", page_limit=2, page_size=20),
            QueryPlan(query=f"{stock_name} {month_token}", sort="score", page_limit=2, page_size=20),
            QueryPlan(query=f"{code6} {date_token}", sort="score", page_limit=2, page_size=20),
            QueryPlan(query=stock_name, sort="time", page_limit=10, page_size=100),
            QueryPlan(query=code6, sort="time", page_limit=10, page_size=100),
        ]
        stock_news = self.collect_window_items(
            plans=stock_plans,
            target_date=target_date,
            window_days=stock_window_days,
            anchor_terms=stock_anchor_terms,
            max_items=max_stock_items,
            scope="stock",
            max_reference_items=4,
        )

        industry_terms = clean_industry_terms(industry_group=industry_group, industry_keywords=industry_keywords)
        industry_plans: List[QueryPlan] = []
        for term in industry_terms[:2]:
            industry_plans.append(QueryPlan(query=f"{term} {date_token}", sort="score", page_limit=1, page_size=20))
            industry_plans.append(QueryPlan(query=f"{term} {month_token}", sort="score", page_limit=1, page_size=20))
        industry_news = self.collect_window_items(
            plans=industry_plans,
            target_date=target_date,
            window_days=industry_window_days,
            anchor_terms=industry_terms,
            max_items=max_industry_items,
            scope="industry",
        )

        return {
            "enabled": True,
            "provider": "eastmoney_search_api",
            "trade_date": trade_date,
            "stock_news": {
                "anchor_terms": stock_anchor_terms,
                **stock_news,
            },
            "industry_news": {
                "anchor_terms": industry_terms,
                "industry_group": industry_group,
                **industry_news,
            },
        }
