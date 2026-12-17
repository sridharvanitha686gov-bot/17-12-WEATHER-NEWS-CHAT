#!/usr/bin/env python3
"""
Weather & Travel Briefing Agent (headless)

On start it:
  1. Fetches live weather from Open-Meteo (no API key).
  2. Fetches two local and two global news stories through Currents API.
  3. Gets umbrella / car-or-bike / travel guidance from Groq (falls back to
     sensible defaults if Groq is unavailable, so the email still goes out).
  4. Emails the report to all recipients through Gmail SMTP.
Then it keeps running and sends a fresh report at each daily time.

It never asks for input. All settings come from environment variables or a
.env file next to the script:

  GMAIL_USER=you@gmail.com
  GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
  WEATHER_RECEIVERS=a@example.com,b@example.com
  CURRENTS_API_KEY=your_currents_api_key
  GROQ_API_KEY=gsk_...                 (optional but recommended)

  # Optional overrides
  WEATHER_SCHEDULE=07:00,18:30
  WEATHER_LAT=11.0161
  WEATHER_LON=76.971
  WEATHER_LOCATION=Coimbatore (CBE), Tamil Nadu, India
  WEATHER_TZ=Asia/Kolkata
  LOCAL_NEWS_QUERY=Coimbatore
  GROQ_MODEL=llama-3.3-70b-versatile
  PREP_LEAD_SECONDS=90

Usage:
  python weather_agent.py              # send now, then run on schedule
  python weather_agent.py --no-initial # skip the startup send
  python weather_agent.py --once       # send once and exit
  python weather_agent.py --preview    # write preview.html, send nothing

Run in the background:
  Linux/macOS:  nohup python weather_agent.py > /dev/null 2>&1 &
  Windows:      pythonw weather_agent.py
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import smtplib
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from groq import Groq

T = TypeVar("T")

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow fall", 73: "Moderate snow fall", 75: "Heavy snow fall",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}

PREFERRED_GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (WeatherAgent/2.0)"}
CURRENTS_API_BASE_URL = "https://api.currentsapi.services/v1"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_env_file(path: str = ".env") -> None:
    """Load KEY=VALUE pairs (optional 'export ' prefix) into os.environ."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


def _split_csv(value: str) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


@dataclass
class Config:
    latitude: float = 11.0161
    longitude: float = 76.971
    location_label: str = "Coimbatore (CBE), Tamil Nadu, India"
    timezone_name: str = "Asia/Kolkata"
    local_news_query: str = "Coimbatore"
    schedule_times: list[str] = field(default_factory=lambda: ["07:00", "18:30"])
    prep_lead_seconds: int = 90
    receivers: list[str] = field(default_factory=list)
    currents_api_key: str = ""
    sender_email: str = ""
    app_password: str = ""
    groq_api_key: str = ""
    groq_model: str = ""
    log_file: str = "weather_agent.log"

    @classmethod
    def from_env(cls) -> "Config":
        env = os.environ
        cfg = cls()
        cfg.latitude = float(env.get("WEATHER_LAT", cfg.latitude))
        cfg.longitude = float(env.get("WEATHER_LON", cfg.longitude))
        cfg.location_label = env.get("WEATHER_LOCATION", cfg.location_label)
        cfg.timezone_name = env.get("WEATHER_TZ", cfg.timezone_name)
        cfg.local_news_query = env.get("LOCAL_NEWS_QUERY", cfg.local_news_query)
        if env.get("WEATHER_SCHEDULE"):
            cfg.schedule_times = _split_csv(env["WEATHER_SCHEDULE"])
        cfg.prep_lead_seconds = int(env.get("PREP_LEAD_SECONDS", cfg.prep_lead_seconds))
        cfg.receivers = _split_csv(env.get("WEATHER_RECEIVERS", ""))
        cfg.currents_api_key = env.get("CURRENTS_API_KEY", "").strip()
        cfg.sender_email = env.get("GMAIL_USER", "").strip()
        cfg.app_password = env.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
        cfg.groq_api_key = env.get("GROQ_API_KEY", "").strip()
        cfg.groq_model = env.get("GROQ_MODEL", "").strip()
        cfg.log_file = env.get("WEATHER_LOG_FILE", cfg.log_file)
        return cfg

    def validate(self, need_email: bool) -> None:
        for t in self.schedule_times:
            datetime.strptime(t, "%H:%M")  # raises ValueError on bad format
        ZoneInfo(self.timezone_name)
        if not self.currents_api_key:
            raise ValueError("Missing required setting: CURRENTS_API_KEY")
        if need_email:
            missing = [
                name for name, val in (
                    ("GMAIL_USER", self.sender_email),
                    ("GMAIL_APP_PASSWORD", self.app_password),
                    ("WEATHER_RECEIVERS", self.receivers),
                ) if not val
            ]
            if missing:
                raise ValueError("Missing required settings: " + ", ".join(missing))


def setup_logger(path: str) -> logging.Logger:
    logger = logging.getLogger("weather_agent")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
        if sys.stdout and sys.stdout.isatty():
            console = logging.StreamHandler(sys.stdout)
            console.setFormatter(fmt)
            logger.addHandler(console)
    return logger


def with_retries(fn: Callable[[], T], logger: logging.Logger, label: str,
                 attempts: int = 3, delay: float = 20.0) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            logger.warning("%s failed (attempt %d/%d): %s", label, attempt, attempts, exc)
            if attempt == attempts:
                raise
            time.sleep(delay)
    raise RuntimeError("unreachable")


# --------------------------------------------------------------------------- #
# Weather (Open-Meteo, no API key)
# --------------------------------------------------------------------------- #
def fetch_weather(cfg: Config) -> dict[str, Any]:
    params = {
        "latitude": cfg.latitude,
        "longitude": cfg.longitude,
        "current": ("temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,rain,showers,weather_code,wind_speed_10m"),
        "daily": ("temperature_2m_max,temperature_2m_min,"
                  "precipitation_probability_max,precipitation_sum,weather_code"),
        "timezone": "auto",
        "forecast_days": 1,
    }
    resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    current, daily = data.get("current", {}), data.get("daily", {})
    code = int(current.get("weather_code", -1))

    def first(key: str, default: Any = None) -> Any:
        values = daily.get(key) or [default]
        return values[0]

    return {
        "latitude": cfg.latitude,
        "longitude": cfg.longitude,
        "timezone": data.get("timezone", cfg.timezone_name),
        "observed_at": current.get("time", datetime.now().isoformat(timespec="minutes")),
        "condition": WMO_WEATHER_CODES.get(code, f"Weather code {code}"),
        "temp_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "wind_kmh": current.get("wind_speed_10m"),
        "precip_mm": current.get("precipitation", 0.0),
        "max_temp_c": first("temperature_2m_max"),
        "min_temp_c": first("temperature_2m_min"),
        "rain_prob_pct": first("precipitation_probability_max"),
        "daily_precip_mm": first("precipitation_sum", 0.0),
    }


# --------------------------------------------------------------------------- #
# News (Currents API)
# --------------------------------------------------------------------------- #
def _currents_headlines(cfg: Config, endpoint: str,
                        params: dict[str, str | int]) -> list[dict[str, str]]:
    headers = {
        **HTTP_HEADERS,
        "Authorization": f"Bearer {cfg.currents_api_key}",
    }
    resp = requests.get(
        f"{CURRENTS_API_BASE_URL}/{endpoint}",
        headers=headers,
        params={**params, "page_size": 10},
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "ok":
        raise ValueError("Currents API returned an unsuccessful response")

    headlines = []
    seen: set[str] = set()
    for article in payload.get("news", []):
        title = str(article.get("title") or "").strip()
        link = str(article.get("url") or "").strip()
        if not title:
            continue
        key = (link or title).casefold()
        if key in seen:
            continue
        seen.add(key)
        source = urlparse(link).netloc.removeprefix("www.")
        headlines.append({
            "title": title,
            "link": link,
            "source": source,
            "description": str(article.get("description") or "").strip(),
            "published": str(article.get("published") or "").strip(),
        })
        if len(headlines) == 2:
            break
    return headlines


def fetch_news(cfg: Config, logger: logging.Logger) -> dict[str, list[dict[str, str]]]:
    if not cfg.currents_api_key:
        raise ValueError("CURRENTS_API_KEY is required to fetch news.")
    logger.info("Fetching local and global news from Currents API.")
    return {
        "local": _currents_headlines(
            cfg,
            "search",
            {"keywords": cfg.local_news_query, "language": "en", "country": "IN"},
        ),
        "global": _currents_headlines(
            cfg,
            "latest-news",
            {"language": "en", "category": "world"},
        ),
    }


# --------------------------------------------------------------------------- #
# Groq guidance (with graceful fallback)
# --------------------------------------------------------------------------- #
def default_guidance(weather: dict[str, Any]) -> dict[str, str]:
    prob = weather.get("rain_prob_pct") or 0
    umbrella = ("Carry an umbrella; rain is likely today." if prob >= 40
                else "An umbrella is optional; rain looks unlikely, but it helps against strong sun.")
    vehicle = ("A car is the safer choice with wet roads expected." if prob >= 50
               else "Either works; a bike is fine for short trips, a car for longer or hotter ones.")
    return {
        "umbrella": umbrella,
        "vehicle": vehicle,
        "tips": "Check road conditions before leaving and stay hydrated.",
        "summary": (f"Hi there, expect {str(weather['condition']).lower()} "
                    f"at around {weather['temp_c']}°C today."),
    }


def generate_guidance(weather: dict[str, Any], cfg: Config, logger: logging.Logger) -> dict[str, str]:
    parsed = default_guidance(weather)
    if not cfg.groq_api_key:
        logger.info("GROQ_API_KEY not set; using default guidance.")
        return parsed

    prompt = f"""
You are a helpful daily travel & weather assistant.
Analyze the weather for {cfg.location_label} in timezone {weather['timezone']}:
- Observed at: {weather['observed_at']}
- Condition: {weather['condition']}
- Temperature: {weather['temp_c']} °C (Feels like: {weather['feels_like_c']} °C)
- Today Min / Max: {weather['min_temp_c']} °C / {weather['max_temp_c']} °C
- Rain Probability: {weather['rain_prob_pct']}%
- Current Precipitation: {weather['precip_mm']} mm | Daily Sum: {weather['daily_precip_mm']} mm
- Humidity: {weather['humidity_pct']}% | Wind: {weather['wind_kmh']} km/h

Give concise, practical guidance for heading out:
1. UMBRELLA: Whether to carry an umbrella and why.
2. VEHICLE: Whether a car or bike is better today (wet roads, wind, heat, rain chance).
3. TIPS: 2-3 short practical tips for stepping out safely and comfortably.
4. SUMMARY_LINE: One friendly sentence starting with "Hi there," summarizing the outlook.

Format strictly with these exact labels, one per line:
UMBRELLA: ...
VEHICLE: ...
TIPS: ...
SUMMARY_LINE: ...
""".strip()

    models = ([cfg.groq_model] if cfg.groq_model else []) + [
        m for m in PREFERRED_GROQ_MODELS if m != cfg.groq_model
    ]
    client = Groq(api_key=cfg.groq_api_key)
    raw = ""
    for model in models:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=350,
            )
            raw = (resp.choices[0].message.content or "").strip()
            if raw:
                logger.info("Guidance generated with Groq model %s.", model)
                break
        except Exception as exc:
            logger.warning("Groq model %s failed: %s", model, exc)

    labels = {"UMBRELLA:": "umbrella", "VEHICLE:": "vehicle", "TIPS:": "tips", "SUMMARY_LINE:": "summary"}
    for line in raw.splitlines():
        clean = line.strip().lstrip("*-• ").replace("**", "")
        for label, key in labels.items():
            if clean.upper().startswith(label):
                value = clean.split(":", 1)[1].strip()
                if value:
                    parsed[key] = value
    return parsed


# --------------------------------------------------------------------------- #
# Email
# --------------------------------------------------------------------------- #
def _safe_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else ""


def _headline_cell(items: list[dict[str, str]]) -> str:
    if not items:
        return html.escape("Headline unavailable right now.")
    blocks = []
    for index, item in enumerate(items, start=1):
        text = html.escape(item["title"])
        source = (
            f' <span style="color:#6b7280;">({html.escape(item["source"])})</span>'
            if item["source"] else ""
        )
        link = _safe_url(item["link"])
        if link:
            text = (
                f'<a href="{html.escape(link, quote=True)}" '
                f'style="color:#374151;text-decoration:underline;">{text}</a>'
            )
        details = ""
        if item.get("description"):
            details += (
                '<div style="margin-top:6px;color:#4b5563;">'
                f'{html.escape(item["description"])}</div>'
            )
        if item.get("published"):
            details += (
                '<div style="margin-top:4px;color:#6b7280;font-size:12px;">'
                f'Published: {html.escape(item["published"])}</div>'
            )
        blocks.append(
            f'<div style="margin-bottom:10px;">{index}. {text}{source}{details}</div>'
        )
    return "".join(blocks)


def build_email_html(weather: dict[str, Any], guidance: dict[str, str],
                     news: dict[str, list[dict[str, str]]], cfg: Config) -> str:
    # (label, value, is_html)
    rows: list[tuple[str, str, bool]] = [
        ("Location", f"{cfg.location_label} ({weather['latitude']}, {weather['longitude']})", False),
        ("Condition", str(weather["condition"]), False),
        ("Temperature", f"{weather['temp_c']} °C (Feels like {weather['feels_like_c']} °C)", False),
        ("Min / Max Today", f"{weather['min_temp_c']} °C / {weather['max_temp_c']} °C", False),
        ("Rain Chance", f"{weather['rain_prob_pct']}% (Precip: {weather['daily_precip_mm']} mm)", False),
        ("Humidity & Wind", f"{weather['humidity_pct']}% | {weather['wind_kmh']} km/h", False),
        ("Local News", _headline_cell(news.get("local", [])), True),
        ("Global News", _headline_cell(news.get("global", [])), True),
    ]

    cell = "padding:10px 12px;border-bottom:1px solid #e5e7eb;"
    body_rows = "\n".join(
        f'<tr><td style="{cell}color:#4b5563;font-weight:600;width:34%;vertical-align:top;">'
        f"{html.escape(label)}</td>"
        f'<td style="{cell}color:#374151;">{val if is_html else html.escape(val)}</td></tr>'
        for label, val, is_html in rows
    )

    return f"""<!DOCTYPE html>
<html>
<body style="margin:0;padding:20px;background-color:#f9fafb;font-family:Arial,Helvetica,sans-serif;color:#374151;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:600px;margin:0 auto;background-color:#ffffff;border:1px solid #e5e7eb;border-radius:6px;">
    <tr>
      <td style="padding:18px 20px;background-color:#f3f4f6;border-bottom:1px solid #e5e7eb;color:#1f2937;font-size:16px;font-weight:600;">
        Daily Weather &amp; Travel Briefing
      </td>
    </tr>
    <tr>
      <td style="padding:16px 20px;font-size:14px;line-height:1.5;color:#374151;">
        <p style="margin:0 0 14px 0;">{html.escape(guidance["summary"])}</p>
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-collapse:collapse;font-size:13px;">
          {body_rows}
        </table>
      </td>
    </tr>
    <tr>
      <td style="padding:12px 20px;background-color:#f9fafb;border-top:1px solid #e5e7eb;font-size:12px;color:#6b7280;">
        Data: Open-Meteo &bull; News: public RSS &bull; Guidance: Groq &bull; Observed {html.escape(str(weather["observed_at"]))}
      </td>
    </tr>
  </table>
</body>
</html>"""


def send_email(cfg: Config, subject: str, html_body: str) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = cfg.sender_email
    msg["To"] = ", ".join(cfg.receivers)
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls()
        server.login(cfg.sender_email, cfg.app_password)
        server.sendmail(cfg.sender_email, cfg.receivers, msg.as_string())


# --------------------------------------------------------------------------- #
# Report pipeline
# --------------------------------------------------------------------------- #
def build_report(cfg: Config, logger: logging.Logger) -> tuple[str, str]:
    """Fetch weather + news, generate guidance, return (subject, html)."""
    weather = with_retries(lambda: fetch_weather(cfg), logger, "Weather fetch", attempts=3, delay=10)
    news = fetch_news(cfg, logger)  # never raises; missing headlines are shown as unavailable
    guidance = generate_guidance(weather, cfg, logger)
    subject = f"Weather & Travel Guide ({weather['condition']}, {weather['temp_c']}°C)"
    return subject, build_email_html(weather, guidance, news, cfg)


def deliver(cfg: Config, logger: logging.Logger, report: tuple[str, str] | None = None) -> bool:
    try:
        subject, body = report or build_report(cfg, logger)
        with_retries(lambda: send_email(cfg, subject, body), logger, "Email send", attempts=3, delay=20)
        logger.info("Sent report to %s", ", ".join(cfg.receivers))
        return True
    except Exception:
        logger.exception("Report delivery failed")
        return False


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #
def next_slot(now: datetime, times: list[str]) -> datetime:
    candidates = []
    for t in times:
        hour, minute = map(int, t.split(":"))
        slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if slot <= now:
            slot += timedelta(days=1)
        candidates.append(slot)
    return min(candidates)


def sleep_until(target: datetime, tz: ZoneInfo) -> None:
    while True:
        remaining = (target - datetime.now(tz)).total_seconds()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 30))


def run_scheduler(cfg: Config, logger: logging.Logger) -> None:
    tz = ZoneInfo(cfg.timezone_name)
    logger.info("Scheduler running for %s (%s).", ", ".join(cfg.schedule_times), cfg.timezone_name)
    while True:
        slot = next_slot(datetime.now(tz), cfg.schedule_times)
        prep_at = slot - timedelta(seconds=cfg.prep_lead_seconds)
        logger.info("Next report at %s", slot.strftime("%Y-%m-%d %H:%M"))

        sleep_until(prep_at, tz)
        report: tuple[str, str] | None = None
        try:
            report = build_report(cfg, logger)  # prepared ahead so it goes out on time
        except Exception:
            logger.exception("Pre-build failed; will retry at send time")

        sleep_until(slot, tz)
        deliver(cfg, logger, report)
        time.sleep(1)  # make sure the next slot is strictly in the future


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Weather & news email agent")
    parser.add_argument("--once", action="store_true", help="send one report and exit")
    parser.add_argument("--no-initial", action="store_true", help="skip the send on startup")
    parser.add_argument("--preview", action="store_true", help="write preview.html and exit")
    args = parser.parse_args()

    load_env_file()
    cfg = Config.from_env()
    logger = setup_logger(cfg.log_file)

    try:
        cfg.validate(need_email=not args.preview)
    except Exception as exc:
        logger.error("Configuration error: %s", exc)
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.preview:
        _, body = build_report(cfg, logger)
        with open("preview.html", "w", encoding="utf-8") as f:
            f.write(body)
        print("Preview written to preview.html")
        return 0

    if not args.no_initial:
        deliver(cfg, logger)

    if args.once:
        return 0

    try:
        run_scheduler(cfg, logger)
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
