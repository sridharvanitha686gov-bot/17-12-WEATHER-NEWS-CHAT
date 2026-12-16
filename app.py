import html
import logging
import os
import smtplib
import time
from dataclasses import dataclass, field
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

import requests
from groq import Groq


@dataclass
class AgentState:
    latitude: float = 11.0161       # Default: Bengaluru inline coordinates
    longitude: float = 76.971
    location_label: str = "Coimbatore (CBE), Tamil Nadu, India"
    timezone_name: str = "Asia/Kolkata"
    schedule_times: list[str] = field(default_factory=lambda: ["07:00", "18:30"])
    prep_lead_seconds: int = 90
    receivers: list[str] = field(default_factory=list)
    groq_model: str = ""
    working_models: list[str] = field(default_factory=list)
    sender_email: str = ""
    app_password: str = ""
    log_file: str = "weather_agent.log"


WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger("weather_agent")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def fetch_open_meteo_weather(lat: float, lon: float) -> dict[str, Any]:
    """Fetch live and daily weather from Open-Meteo without an API key."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,rain,showers,weather_code,wind_speed_10m"
        ),
        "daily": (
            "temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,precipitation_sum,weather_code"
        ),
        "timezone": "auto",
        "forecast_days": 1,
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    current = data.get("current", {})
    daily = data.get("daily", {})
    code = int(current.get("weather_code", -1))

    return {
        "latitude": lat,
        "longitude": lon,
        "timezone": data.get("timezone", "Asia/Kolkata"),
        "observed_at": current.get("time", datetime.now().isoformat(timespec="minutes")),
        "condition": WMO_WEATHER_CODES.get(code, f"Weather code {code}"),
        "temp_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "wind_kmh": current.get("wind_speed_10m"),
        "precip_mm": current.get("precipitation", 0.0),
        "max_temp_c": (daily.get("temperature_2m_max") or [None])[0],
        "min_temp_c": (daily.get("temperature_2m_min") or [None])[0],
        "rain_prob_pct": (daily.get("precipitation_probability_max") or [None])[0],
        "daily_precip_mm": (daily.get("precipitation_sum") or [0.0])[0],
    }


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        api_key = input("Enter GROQ_API_KEY: ").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is required to call Groq.")
    return Groq(api_key=api_key)


def check_working_groq_models(state: AgentState) -> list[str]:
    """List models from Groq API and verify working chat models."""
    client = get_groq_client()
    models_resp = client.models.list()
    model_ids = [m.id for m in getattr(models_resp, "data", []) if getattr(m, "id", None)]

    if not model_ids:
        raise RuntimeError("No models returned by Groq API.")

    preferred = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "gemma2-9b-it",
    ]
    working: list[str] = []

    candidates = [m for m in preferred if m in model_ids] + [
        m for m in model_ids if m not in preferred and "whisper" not in m.lower()
    ]

    for model_id in candidates[:6]:
        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=5,
                temperature=0,
            )
            if completion.choices and completion.choices[0].message.content:
                working.append(model_id)
        except Exception:
            continue

    if not working:
        raise RuntimeError("None of the checked Groq models responded to a test prompt.")

    state.working_models = working
    state.groq_model = working[0]
    return working


def generate_travel_guidance(weather: dict[str, Any], state: AgentState) -> dict[str, str]:
    """Use Groq LLM to produce umbrella, car/bike, and travel guidance."""
    if not state.groq_model:
        check_working_groq_models(state)

    client = get_groq_client()
    prompt = f"""
You are a helpful daily travel & weather assistant.
Analyze the weather data below for {state.location_label} ({weather['latitude']}, {weather['longitude']}) in timezone {weather['timezone']}:
- Observed at: {weather['observed_at']}
- Condition: {weather['condition']}
- Temperature: {weather['temp_c']} °C (Feels like: {weather['feels_like_c']} °C)
- Today Min / Max: {weather['min_temp_c']} °C / {weather['max_temp_c']} °C
- Rain Probability: {weather['rain_prob_pct']}%
- Current Precipitation: {weather['precip_mm']} mm | Daily Sum: {weather['daily_precip_mm']} mm
- Humidity: {weather['humidity_pct']}% | Wind: {weather['wind_kmh']} km/h

Provide concise, practical guidance for heading out:
1. UMBRELLA: Whether to carry an umbrella and why.
2. VEHICLE (CAR VS BIKE): Whether a car or bike is better suited today (wet roads, wind, heat, rain chance).
3. TRAVEL TIPS: 2-3 short practical tips for stepping out safely and comfortably.
4. SUMMARY_LINE: One friendly sentence starting with "Hi there," summarizing today's trip outlook.

Format strictly with these exact labels:
UMBRELLA: ...
VEHICLE: ...
TIPS: ...
SUMMARY_LINE: ...
""".strip()

    resp = client.chat.completions.create(
        model=state.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=350,
    )
    raw = (resp.choices[0].message.content or "").strip()

    parsed = {
        "umbrella": "Carry an umbrella if rain probability is elevated.",
        "vehicle": "Choose a car for rain/heat protection or a bike for short, clear-weather trips.",
        "tips": "Check road conditions and stay hydrated before leaving.",
        "summary": f"Hi there, current conditions show {weather['condition']} at {weather['temp_c']}°C.",
    }

    for line in raw.splitlines():
        upper = line.upper().strip()
        if upper.startswith("UMBRELLA:"):
            parsed["umbrella"] = line.split(":", 1)[1].strip()
        elif upper.startswith("VEHICLE:"):
            parsed["vehicle"] = line.split(":", 1)[1].strip()
        elif upper.startswith("TIPS:"):
            parsed["tips"] = line.split(":", 1)[1].strip()
        elif upper.startswith("SUMMARY_LINE:"):
            parsed["summary"] = line.split(":", 1)[1].strip()

    return parsed


def build_clean_table_email(weather: dict[str, Any], guidance: dict[str, str]) -> str:
    """Clean, soft-toned, table-based HTML email with no high-contrast colors."""
    rows = [
        ("Location / Coordinates", f"{weather['latitude']}, {weather['longitude']} ({weather['timezone']})"),
        ("Condition", str(weather["condition"])),
        ("Temperature", f"{weather['temp_c']} °C (Feels like {weather['feels_like_c']} °C)"),
        ("Min / Max Today", f"{weather['min_temp_c']} °C / {weather['max_temp_c']} °C"),
        ("Rain Chance", f"{weather['rain_prob_pct']}% (Precip: {weather['daily_precip_mm']} mm)"),
        ("Humidity & Wind", f"{weather['humidity_pct']}% | {weather['wind_kmh']} km/h"),
        ("Umbrella Advice", guidance["umbrella"]),
        ("Car or Bike", guidance["vehicle"]),
        ("Travel Tips", guidance["tips"]),
    ]

    table_rows_html = "\n".join(
        f"""
        <tr>
          <td style="padding: 10px 12px; border-bottom: 1px solid #e5e7eb; color: #4b5563; font-weight: 600; width: 34%;">
            {html.escape(label)}
          </td>
          <td style="padding: 10px 12px; border-bottom: 1px solid #e5e7eb; color: #374151;">
            {html.escape(val)}
          </td>
        </tr>
        """
        for label, val in rows
    )

    return f"""<!DOCTYPE html>
<html>
<body style="margin: 0; padding: 20px; background-color: #f9fafb; font-family: Arial, Helvetica, sans-serif; color: #374151;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width: 600px; margin: 0 auto; background-color: #ffffff; border: 1px solid #e5e7eb; border-radius: 6px;">
    <tr>
      <td style="padding: 18px 20px; background-color: #f3f4f6; border-bottom: 1px solid #e5e7eb; color: #1f2937; font-size: 16px; font-weight: 600;">
        Daily Weather &amp; Travel Briefing
      </td>
    </tr>
    <tr>
      <td style="padding: 16px 20px; font-size: 14px; line-height: 1.5; color: #374151;">
        <p style="margin: 0 0 14px 0;">{html.escape(guidance["summary"])}</p>
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-collapse: collapse; font-size: 13px;">
          {table_rows_html}
        </table>
      </td>
    </tr>
    <tr>
      <td style="padding: 12px 20px; background-color: #f9fafb; border-top: 1px solid #e5e7eb; font-size: 12px; color: #6b7280;">
        Data: Open-Meteo &bull; Guidance: Groq ({html.escape(str(weather["observed_at"]))})
      </td>
    </tr>
  </table>
</body>
</html>"""


def ensure_smtp_credentials(state: AgentState) -> tuple[str, str]:
    sender = state.sender_email or os.getenv("GMAIL_USER", "").strip()
    password = state.app_password or os.getenv("GMAIL_APP_PASSWORD", "").strip()

    if not sender:
        sender = input("Enter sender Gmail address: ").strip()
    if not password:
        password = input("Enter Gmail App Password: ").strip()

    state.sender_email = sender
    state.app_password = password
    return sender, password


def send_email_smtp(state: AgentState, subject: str, html_body: str) -> None:
    if not state.receivers:
        raise ValueError("No recipient email addresses configured.")

    sender, password = ensure_smtp_credentials(state)
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(state.receivers)
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
        server.starttls()
        server.login(sender, password)
        server.sendmail(sender, state.receivers, msg.as_string())


def run_report(state: AgentState, send_email: bool) -> str:
    weather = fetch_open_meteo_weather(state.latitude, state.longitude)
    guidance = generate_travel_guidance(weather, state)
    html_email = build_clean_table_email(weather, guidance)

    if send_email:
        subject = f"Weather & Travel Guide ({weather['condition']}, {weather['temp_c']}°C)"
        send_email_smtp(state, subject, html_email)
        return f"Sent weather report to {', '.join(state.receivers)}."
    return html_email


def start_scheduler_loop(state: AgentState) -> None:
    if not state.receivers:
        print("Add at least one recipient first (Option 7).")
        return
    ensure_smtp_credentials(state)
    print(f"Current time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"Scheduler active for {', '.join(state.schedule_times)} daily (Ctrl+C to stop)...")
    sent_keys: set[str] = set()
    try:
        while True:
            now = datetime.now()
            today_str = now.strftime("%Y-%m-%d")
            now_hm = now.strftime("%H:%M")
            for slot in state.schedule_times:
                key = f"{today_str} {slot}"
                if now_hm == slot and key not in sent_keys:
                    sent_keys.add(key)
                    try:
                        msg = run_report(state, send_email=True)
                        print(f"[{now}] {msg}")
                        return
                    except Exception as exc:
                        print(f"[{now}] Scheduled run failed: {exc}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nScheduler stopped.")


def load_initial_receivers() -> list[str]:
    env_val = os.getenv("WEATHER_RECEIVERS", "").strip()
    if env_val:
        return [r.strip() for r in env_val.split(",") if r.strip()]
    return []


def print_menu() -> None:
    print(
        """
1. Send weather report now
2. Preview report (no e-mail)
3. Start scheduler
4. Check Groq models
5. Test Gmail login
6. Edit schedule time
7. Edit recipients
8. Show settings
0. Exit
""".strip()
    )


def action(state: AgentState, choice: str, logger: logging.Logger) -> None:
    if choice == "1":
        if not state.receivers:
            raw = input("Enter recipient email(s), comma-separated: ").strip()
            state.receivers = [r.strip() for r in raw.split(",") if r.strip()]
        result = run_report(state, send_email=True)
        logger.info(result)
        print(result)
    elif choice == "2":
        print(run_report(state, send_email=False))
    elif choice == "3":
        start_scheduler_loop(state)
    elif choice == "4":
        working = check_working_groq_models(state)
        print("Working Groq models:", ", ".join(working))
        print("Selected model:", state.groq_model)
    elif choice == "5":
        sender, password = ensure_smtp_credentials(state)
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.starttls()
            server.login(sender, password)
        print("Gmail SMTP login succeeded.")
    elif choice == "6":
        new_time = input("Enter schedule time (HH:MM, 24h): ").strip()
        datetime.strptime(new_time, "%H:%M")
        state.schedule_times = [new_time]
        print(f"Schedule updated to {new_time}.")
    elif choice == "7":
        raw = input("Enter recipient email(s), comma-separated: ").strip()
        state.receivers = [r.strip() for r in raw.split(",") if r.strip()]
        print("Updated recipients:", state.receivers)
    elif choice == "8":
        print("\nSettings")
        print("--------")
        print(f"Location        : {state.location_label} ({state.latitude}, {state.longitude})")
        print(f"Time zone       : {state.timezone_name} (now {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
        print(f"Schedule        : {', '.join(f'{t}:00' for t in state.schedule_times)}")
        print(f"Prep lead       : {state.prep_lead_seconds}s")
        print(f"Sender          : {state.sender_email or os.getenv('GMAIL_USER', '(not set)')}")
        print(f"Receivers       : {', '.join(state.receivers) if state.receivers else '(not set)'}")
        print(f"Groq key        : {'set' if os.getenv('GROQ_API_KEY') else '(prompt on use)'}")
        print(f"Gmail password  : {'set' if (state.app_password or os.getenv('GMAIL_APP_PASSWORD')) else '(prompt on use)'}")
        print(f"Working models  : {', '.join(state.working_models) if state.working_models else '(not checked yet)'}")
        print(f"Log file        : {os.path.abspath(state.log_file)}")
    elif choice == "0":
        print("Exiting.")
        raise SystemExit(0)
    else:
        print("Invalid option.")


def load_env_file(path: str = ".env") -> None:
    """Load key=value pairs (with optional 'export ' prefix) from a .env file into os.environ."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


def main() -> None:
    load_env_file()
    state = AgentState(receivers=load_initial_receivers())
    logger = setup_logger(state.log_file)

    while True:
        print("\n1. Direct send")
        print("2. Scheduler")
        print("3. Edit recipients")
        print("4. Edit timing")
        print("0. Exit")
        choice = input("\nSelect option: ").strip()

        try:
            if choice == "1":
                action(state, "1", logger)
                print(f"Weather pigeon flew out at {datetime.now().strftime('%I:%M %p')} — inbox ambushed!")
            elif choice == "2":
                print(f"Scheduled time(s): {', '.join(state.schedule_times)}")
                confirm = input("Confirm starting scheduler? (y/n): ").strip().lower()
                if confirm not in ("y", "yes"):
                    print("Cancelled.")
                    continue
                action(state, "3", logger)
            elif choice == "3":
                action(state, "7", logger)
            elif choice == "4":
                action(state, "6", logger)
            elif choice == "0":
                print("Exiting.")
                break
            else:
                print("Invalid option.")
        except KeyboardInterrupt:
            print("\nStopped.")
        except requests.RequestException as exc:
            logger.error("Request failed: %s", exc)
            print(f"\nRequest failed: {exc}\n")
        except (RuntimeError, ValueError) as exc:
            logger.error("Error: %s", exc)
            print(f"\nError: {exc}\n")
        except Exception as exc:
            logger.exception("Unexpected error: %s", exc)
            print(f"\nUnexpected error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()