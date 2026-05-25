# 🎭 VADER Sentiment Analyzer

A lightweight sentiment analysis web app built with **Python + Streamlit**, using the **VADER** (Valence Aware Dictionary and sEntiment Reasoner) model from NLTK.

Designed for drama script and dialogue research.

---

## Features

- **Single Text Analysis** — gauge chart + score breakdown
- **Batch / Script Analysis** — analyze multiple lines, color-coded table, CSV export
- **Sentence-level Timeline** — plot emotion trajectory across a scene

## Quick Start (local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud (free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as entry point
4. Deploy!

## Tech Stack

| Tool | Purpose |
|------|---------|
| [Streamlit](https://streamlit.io) | Web UI |
| [NLTK VADER](https://www.nltk.org/) | Sentiment analysis |
| [Plotly](https://plotly.com) | Interactive charts |
| [Pandas](https://pandas.pydata.org) | Data handling |
