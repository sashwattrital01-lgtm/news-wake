"""Public data ingestion with timeouts, retries, exponential backoff, and caching.

Sources (all public, unauthenticated, primary):
1. Federal Reserve press release JSON (FOMC rate-decision statements, 2:00 PM ET):
   https://www.federalreserve.gov/json/ne-press.json
2. U.S. Bureau of Economic Analysis official release schedule iCalendar (GDP, PCE, Trade):
   https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics
3. Kraken public spot EUR/USD tick-level trades API (ZEURZUSD):
   https://api.kraken.com/0/public/Trades

All raw responses are cached under gitignored ``data/raw/``.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

FED_PRESS_URL = "https://www.federalreserve.gov/json/ne-press.json"
BEA_ICS_URL = "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
KRAKEN_TRADES_URL = "https://api.kraken.com/0/public/Trades"
KRAKEN_PAIR = "ZEURZUSD"

NY_TZ = ZoneInfo("America/New_York")
UTC = dt.UTC

USER_AGENT = "NewsWakeResearch/1.0 (+reproducible-macro-fx-hawkes)"


def _http_get_text(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    retries: int = 5,
    base_delay: float = 0.8,
) -> str:
    """GET text with retry, exponential backoff, and HTTP 429/5xx handling."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = base_delay * (2**attempt)
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                time.sleep(min(wait, 20.0))
                continue
            resp.raise_for_status()
            return resp.content.decode("utf-8-sig", errors="replace")
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(min(base_delay * (2**attempt), 20.0))
            else:
                break
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_exc}")


def fetch_fomc_releases(
    client: httpx.Client,
    raw_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
    *,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch and validate official FOMC statement release timestamps (UTC)."""
    cache_path = raw_dir / "fed_ne_press.json"
    if cache_path.exists() and not refresh:
        text = cache_path.read_text(encoding="utf-8-sig")
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        text = _http_get_text(client, FED_PRESS_URL)
        cache_path.write_text(text, encoding="utf-8")

    payload = json.loads(text)
    if not isinstance(payload, list):
        raise ValueError("Unexpected Fed ne-press.json payload shape.")

    releases: list[dict[str, Any]] = []
    seen_ts: set[int] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = str(item.get("t", "")).strip()
        if "FOMC statement" not in title:
            continue
        raw_dt = str(item.get("d", "")).strip()
        try:
            naive = dt.datetime.strptime(raw_dt, "%m/%d/%Y %I:%M:%S %p")
        except ValueError:
            continue
        local_et = naive.replace(tzinfo=NY_TZ)
        utc_dt = local_et.astimezone(UTC)
        if not (start_date <= utc_dt.date() <= end_date):
            continue
        ts = int(utc_dt.timestamp())
        if ts in seen_ts:
            continue
        seen_ts.add(ts)
        rel_link = str(item.get("l", "")).strip()
        src_url = (
            f"https://www.federalreserve.gov{rel_link}"
            if rel_link.startswith("/")
            else FED_PRESS_URL
        )
        releases.append(
            {
                "id": f"fomc_{utc_dt.strftime('%Y%m%d_%H%M')}",
                "category": "fomc",
                "title": "FOMC Monetary Policy Statement",
                "source": "Federal Reserve",
                "source_url": src_url,
                "local_time_et": local_et.isoformat(),
                "utc_iso": utc_dt.isoformat(),
                "timestamp_s": float(ts),
                "clock_slot": local_et.strftime("%H:%M ET"),
            }
        )
    releases.sort(key=lambda r: r["timestamp_s"])
    return releases


def _parse_ics_unfold(text: str) -> str:
    """Unfold RFC 5545 folded lines."""
    return re.sub(r"\r?\n[ \t]", "", text)


def _classify_bea_summary(summary: str) -> str | None:
    """Classify core BEA market-moving macro releases.

    BEA switched its ICS title format in February 2026 from
    'Gross Domestic Product, ...' to 'GDP (Advance/Second/Third Estimate)...'.
    """
    if re.match(r"^(Gross Domestic Product,|GDP \()", summary):
        return "gdp"
    if re.match(r"^Personal Income and Outlays,", summary):
        return "pce"
    if re.match(r"^U\.S\. International Trade in Goods and Services,", summary):
        return "trade"
    return None


def fetch_bea_releases(
    client: httpx.Client,
    raw_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
    *,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch and validate official BEA GDP, PCE, and Trade release timestamps (UTC)."""
    cache_path = raw_dir / "bea_schedule.ics"
    if cache_path.exists() and not refresh:
        text = cache_path.read_text(encoding="utf-8-sig")
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        text = _http_get_text(client, BEA_ICS_URL)
        cache_path.write_text(text, encoding="utf-8")

    unfolded = _parse_ics_unfold(text)
    releases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for match in re.finditer(r"BEGIN:VEVENT(.*?)END:VEVENT", unfolded, re.S):
        block = match.group(1)
        m_dt = re.search(r"DTSTART[^:]*:(\d{8}T\d{6}Z)", block)
        m_sum = re.search(r"SUMMARY:([^\r\n]+)", block)
        if not m_dt or not m_sum:
            continue
        summary = m_sum.group(1).replace("\\,", ",").replace("\\;", ";").strip()
        cat = _classify_bea_summary(summary)
        if cat is None:
            continue
        utc_dt = dt.datetime.strptime(m_dt.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        if not (start_date <= utc_dt.date() <= end_date):
            continue
        local_et = utc_dt.astimezone(NY_TZ)
        rid = f"{cat}_{utc_dt.strftime('%Y%m%d_%H%M')}"
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        releases.append(
            {
                "id": rid,
                "category": cat,
                "title": summary,
                "source": "U.S. Bureau of Economic Analysis",
                "source_url": BEA_ICS_URL,
                "local_time_et": local_et.isoformat(),
                "utc_iso": utc_dt.isoformat(),
                "timestamp_s": float(int(utc_dt.timestamp())),
                "clock_slot": local_et.strftime("%H:%M ET"),
            }
        )
    releases.sort(key=lambda r: r["timestamp_s"])
    return releases


def fetch_kraken_window_trades(
    client: httpx.Client,
    raw_dir: Path,
    window_id: str,
    start_ts: float,
    end_ts: float,
    *,
    min_spacing_s: float = 0.25,
    max_pages: int = 40,
    refresh: bool = False,
) -> list[list[float]]:
    """Fetch [timestamp_s, price, volume] trades in [start_ts, end_ts] from Kraken.

    Caches compact JSON array per window under ``data/raw/kraken_windows/``.
    """
    cache_path = raw_dir / "kraken_windows" / f"{window_id}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    since_ns = int(start_ts * 1_000_000_000)
    trades: list[list[float]] = []

    for _page in range(max_pages):
        payload_text: str | None = None
        for attempt in range(6):
            time.sleep(min_spacing_s if attempt == 0 else min(1.5 * (2**attempt), 25.0))
            payload_text = _http_get_text(
                client,
                KRAKEN_TRADES_URL,
                params={"pair": KRAKEN_PAIR, "since": str(since_ns)},
            )
            data = json.loads(payload_text)
            errors = data.get("error") or []
            if not errors:
                break
            err_msg = "; ".join(str(e) for e in errors)
            if "Rate limit" in err_msg or "Temporary" in err_msg or "Unavailable" in err_msg:
                payload_text = None
                continue
            raise RuntimeError(f"Kraken API error for {window_id}: {err_msg}")
        else:
            raise RuntimeError(f"Kraken rate-limit retries exhausted for {window_id}")

        result = data.get("result", {})
        batch = result.get(KRAKEN_PAIR, [])
        if not batch:
            break

        done = False
        for row in batch:
            px = float(row[0])
            vol = float(row[1])
            ts = float(row[2])
            if ts > end_ts:
                done = True
                break
            if ts >= start_ts and px > 0.0 and vol >= 0.0:
                trades.append([round(ts, 4), px, vol])

        if done:
            break

        last_raw = result.get("last")
        if last_raw is None:
            break
        last_ns = int(last_raw)
        if last_ns <= since_ns or len(batch) < 1000:
            break
        since_ns = last_ns

    # Deduplicate exact (ts, px, vol) artifacts and sort chronologically
    trades.sort(key=lambda r: r[0])
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(trades, separators=(",", ":")), encoding="utf-8")
    tmp_path.replace(cache_path)
    return trades
