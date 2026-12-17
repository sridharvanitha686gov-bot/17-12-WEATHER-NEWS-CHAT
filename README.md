# Weather & Travel Agent

Fetches coordinate-based weather via Open-Meteo (no API key required), gets two local and two global news stories from Currents API, evaluates travel guidance via Groq, formats a soft-toned HTML email, and delivers via SMTP.

## Quick Start
```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
export CURRENTS_API_KEY="your_currents_api_key"
export GMAIL_USER="your_email@gmail.com"
export GMAIL_APP_PASSWORD="your_16_char_app_password"
export WEATHER_RECEIVERS="recipient@example.com"
python app.py
```

## GitHub Actions schedule

The workflow in `.github/workflows/weather-email.yml` sends emails daily at 07:00 and 18:30 Asia/Kolkata (01:30 and 13:00 UTC). GitHub may delay scheduled runs during high load. Use **Actions → Scheduled weather email → Run workflow** to send manually.

Add these repository actions secrets under **Settings → Secrets and variables → Actions**:

- `CURRENTS_API_KEY`
- `GMAIL_USER`
- `GMAIL_APP_PASSWORD`
- `WEATHER_RECEIVERS`
- `GROQ_API_KEY` (optional)"# 17-12-WEATHER-NEWS-CHAT" 
