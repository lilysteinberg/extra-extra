# Extra! Extra!

A personalized AI-powered news dashboard that delivers short, digestible briefings based on top headlines and your stated interests.

## How it works

### Data Fetching & API Layer

Before searching for news, the system passes the user's raw interests to Claude Haiku, which expands them into 2–4 targeted search queries packed with synonyms and industry terms to catch better headline matches. For broad top stories, the layer pulls from the New York Times Article Search API, strictly limiting results to hard news from the last 24 hours while filtering out fluff like games and corrections. For personalized content, it runs the expanded queries through both the NYT API (7-day window) and the GNews API. If this tailored search yields fewer than 8 articles, the system tops off the pool with general NYT top stories to ensure the downstream agents have enough data to work with. Finally, a Python script cleans up the combined list by removing duplicate URLs and filling in any missing fields.

### Agent 1 — Dedup Agent (Haiku + Titan Embeddings)

Generates Amazon Titan embeddings for every article abstract and uses cosine similarity (threshold: 0.85) to cluster articles covering the same story across sources. Uses Haiku to confirm that flagged clusters are genuinely about the same event rather than just the same topic.

### Agent 2 — Merger Agent (Haiku)

Takes each confirmed duplicate cluster and synthesizes all articles into a single unified card. Sorts the cluster by source reputation (NYT, Reuters, and AP ranked highest), cites the two most reputable sources with links to both, and selects the best available image from anywhere in the cluster.

### Agent 3 — Classifier Agent (Haiku)

Receives the full article pool alongside the user's free-form interest string and geographic preference. For Top Stories, selects 2–3 broadly significant articles a reasonable adult would feel they missed. For Tailored Stories, applies a personalization ranking: stories matching the user's stated interests are prioritized first, with preference given to articles that are also relevant to the user's specified country or region. When local coverage is thin, falls back to globally relevant stories tied to the user's interests. Selects 3–5 stories on distinct topics.

### Agent 4 — Synthesis Agent (Haiku)

Generates a structured briefing card for each classified article containing: what happened, why it matters, how it may affect the user given their stated interests and geographic focus, an optional direct quote if one appears in the abstract, and source attribution with a link.

### Agent 5 — Formatter Agent (Haiku)

Assembles the final JSON payload containing `top_stories`, `tailored_stories`, and a metadata block with the last refresh timestamp, today's refresh count, and seconds until the next scheduled auto-refresh. Validates the full structure and fills any missing optional fields with null.

## Setup

### 1. Prerequisites
- Python 3.11+
- AWS account with Bedrock access (Claude Haiku and Titan Embeddings enabled in your region)
- NYT Developer API key: https://developer.nytimes.com — enable the **Article Search API**
- GNews API key: https://gnews.io

### 2. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 3. Configure credentials
Copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

Edit `.env`:
```
NYT_API_KEY=your_nyt_api_key_here
GNEWS_API_KEY=your_gnews_api_key_here
AWS_REGION=us-west-2
AWS_ACCESS_KEY_ID=your_access_key_id
AWS_SECRET_ACCESS_KEY=your_secret_access_key
AWS_SESSION_TOKEN=your_session_token   # required for SSO/temporary credentials
```

### 4. Run the backend
```bash
cd backend
python app.py
```

The Flask server starts on `http://localhost:5000`.

### 5. Open the frontend
Open `frontend/index.html` in your browser.

## Usage

- **Settings** (gear icon, top-left): enter your interests in free-form text (e.g. "jazz, sumo wrestling, Japanese cinema") and an optional country or region focus
- **Save & Refresh**: saves your preferences and updates your Tailored Stories immediately
- **Auto-refresh**: the dashboard refreshes automatically every 6 hours
- **Force refresh** (dev): visit `http://localhost:5000/dashboard?force=true` to bypass the cache

## Project structure

```
backend/
├── app.py          Flask server (3 REST endpoints)
├── pipeline.py     6-agent sequential orchestrator
├── agents.py       All 6 agent definitions and prompts
├── nyt_client.py   NYT Article Search API client
├── ap_client.py    GNews API client
├── embeddings.py   Titan embeddings + cosine similarity clustering
├── hash_store.py   SQLite content hash deduplication
├── scheduler.py    APScheduler 6-hour background refresh
└── requirements.txt

frontend/
└── index.html      Single-page dashboard (HTML + CSS + JS)
```
