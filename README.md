# Weather & Travel Agent

Fetches coordinate-based weather via Open-Meteo (no API key required), evaluates travel/vehicle guidance via Groq, formats a soft-toned table HTML email, and delivers via SMTP.

## Quick Start
```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
export GMAIL_USER="your_email@gmail.com"
export GMAIL_APP_PASSWORD="your_16_char_app_password"
python app.py