# 🔥 Influencer Match Engine

> Type your product → set follower target + region → AI auto-discovers & ranks the best Instagram influencers to sponsor.

---

## How it works

```
Brand description + follower target + region
        ↓
NLP detects niche (or you pick it)
        ↓
Scrapes Instagram hashtags to discover influencers automatically
        ↓
Filters by follower range tolerance (±20% or ±50%)
        ↓
NLP semantic similarity: brand description vs influencer content
        ↓
Composite score = NLP match + follower proximity + avg views
        ↓
React frontend shows ranked cards with match %, engagement, follower fit
```

---

## Project structure

```
influencer-matcher/
├── backend/
│   ├── app.py            ← Flask API + NLP pipeline
│   └── requirements.txt  ← Python dependencies
└── frontend/
    └── index.html        ← Full frontend (open in browser)
```

---

## Setup

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
# Runs at http://localhost:5000
```

### 2. Frontend

Just open `frontend/index.html` in your browser.
Or serve it locally:
```bash
cd frontend
npx serve .
```

> **Note:** The frontend works in demo mode even without the backend running — it shows sample data so you can see the full UI.

---

## API

```
POST http://localhost:5000/api/match
Content-Type: application/json

{
  "brand_description": "Organic plant-based protein for fitness lovers",
  "target_followers": 10000,
  "tolerance_pct": 50,
  "region": "Indian (Hindi / English)",
  "niche": "auto",
  "rank_by": ["followers", "views"]
}
```

### Response
```json
{
  "niche_detected": "fitness",
  "results": [
    {
      "username": "...",
      "bio": "...",
      "follower_count": 11200,
      "avg_likes": 3800,
      "engagement_rate": 33.9,
      "category": "fitness",
      "nlp_match": 94.2,
      "follower_score": 98.0,
      "composite_score": 96.1
    }
  ]
}
```

---

## Scoring formula

| Signal | Weight |
|--------|--------|
| NLP semantic match (sentence-transformers) | 50% |
| Follower proximity to target | 30% |
| Avg likes / views | 20% |

Weights shift based on the "Rank by" checkboxes selected by the user.

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Instagram scraping | `instaloader` (no API key needed) |
| NLP embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Similarity | `scikit-learn` cosine similarity |
| Backend | Flask + flask-cors |
| Frontend | Vanilla HTML/CSS/JS |

---

## Tips

- Instagram may rate-limit heavy scraping. The backend has built-in delays.
- For production, cache scraped profiles in SQLite or Redis.
- You can deploy the backend to Railway, Render, or any Python host.
