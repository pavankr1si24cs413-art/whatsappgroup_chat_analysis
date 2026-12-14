# ChatPulse — WhatsApp Group Chat Analysis (NLP Project)

A complete, end-to-end Natural Language Processing (NLP) web application for analyzing WhatsApp group chats. Built with **Python (Scikit-Learn, NLTK, Pandas, Starlette)** and a responsive, zero-dependency interactive web dashboard.

## Features

- **Multi-Format WhatsApp Parser**: Supports Android (`DD/MM/YYYY, HH:MM - Name: msg`) and iOS (`[DD/MM/YYYY, HH:MM:SS AM] Name: msg`) exports, `.txt` and `.zip` archives, 12h/24h clocks, multiline messages, system events, deleted messages, media placeholders, URLs, and `@mentions`.
- **Sentiment & Emotion Analysis**: Lexicon + emoji + negation/intensifier NLP engine scoring every message from `-1.0` to `+1.0` and classifying 6 emotions (*Joy, Excitement, Gratitude, Curiosity, Frustration, Sadness*).
- **Topic Modeling (Scikit-Learn NMF + TF-IDF)**: Automatically discovers latent conversation topics, top weighted keywords, topic shares, and representative messages.
- **Keywords, N-grams & Signature Words**: Extracts TF-IDF weighted word cloud terms, bigrams/trigrams, and per-member distinctive vocabulary.
- **Social Network & Conversation Dynamics**: Builds a directed reply/interaction graph, detects conversation starters/closers, median response latency, hourly × weekday heatmaps, chronotypes (Night Owl vs Early Bird), and member personality badges.
- **Semantic Chat Explorer**: TF-IDF cosine-similarity search + multi-facet filters (member, sentiment, emotion, topic, links, questions) with WhatsApp-style chat bubbles.
- **Exportable HTML/JSON Report**: Download a standalone summary report of the analysis.

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/pavankr1si24cs413-art/whatsappgroup_chat_analysis.git
cd whatsappgroup_chat_analysis
```

### 2. Install dependencies & start the server

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"; python -m uvicorn whatsapp_nlp.app:app --host 127.0.0.1 --port 8080
```

Then open **http://127.0.0.1:8080** in your browser.

> A built-in sample group chat loads automatically on startup, and you can switch samples or upload your own `.txt` / `.zip` WhatsApp export anytime.

## How to Export a WhatsApp Chat

- **Android**: Open group chat -> `⋮` (More) -> `More` -> `Export chat` -> `Without media` -> save `.txt` or `.zip`.
- **iPhone (iOS)**: Open group chat -> tap group name -> `Export Chat` -> `Without Media` -> save `.zip` or `_chat.txt`.

## Project Structure

```text
whatsappgroup_chat_analysis/
├── README.md
├── requirements.txt
├── run.sh
├── sample_data/
│   ├── college_tech_group.txt
│   └── startup_team_chat.txt
├── src/
│   └── whatsapp_nlp/
│       ├── __init__.py
│       ├── app.py          # Starlette REST API & static file server
│       ├── nlp_engine.py   # Sentiment, Emotion, TF-IDF, NMF Topics, Network & Insights
│       └── parser.py       # Android/iOS WhatsApp .txt/.zip parser
├── static/
│   ├── app.js              # Interactive charts, SVG network graph, search & theme logic
│   ├── index.html          # Accessible responsive dashboard UI
│   └── styles.css          # Modern light/dark design system
└── tests/
    ├── test_api.py
    ├── test_nlp_engine.py
    └── test_parser.py
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
