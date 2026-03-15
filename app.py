from flask import Flask, request, jsonify
from flask_cors import CORS
import instaloader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
import time

app = Flask(__name__)
CORS(app)

model = SentenceTransformer('all-MiniLM-L6-v2')

# Hashtag seeds per niche + region
NICHE_HASHTAGS = {
    "fitness":   ["fitnessmotivation", "gym", "workout", "fitlife", "protein", "bodybuilding"],
    "food":      ["foodblogger", "foodie", "homecooking", "recipe", "instafood", "healthyfood"],
    "travel":    ["travelblogger", "wanderlust", "travelgram", "explore", "adventure"],
    "fashion":   ["fashion", "ootd", "style", "fashionblogger", "outfitoftheday"],
    "beauty":    ["beauty", "skincare", "makeup", "beautyblogger", "glowup"],
    "tech":      ["tech", "gadgets", "coding", "developer", "startup", "aitools"],
    "lifestyle": ["lifestyle", "motivation", "wellness", "mindset", "selfcare"],
}

REGION_HASHTAGS = {
    "Indian (Hindi / English)": ["india", "indian", "bharath", "desi", "mumbai", "delhi", "bangalore"],
    "English (Global)":         ["usa", "uk", "australia", "global", "worldwide"],
    "French":                   ["france", "paris", "francais", "french"],
    "Spanish":                  ["españa", "mexico", "latino", "spanish", "hablaespanol"],
    "Arabic":                   ["arabic", "arab", "middleeast", "خليجي"],
}

CATEGORY_KEYWORDS = {
    "fitness":   ["gym","workout","fitness","muscle","protein","training","exercise","gains","lifting","cardio"],
    "food":      ["recipe","food","cooking","eat","delicious","chef","meal","taste","kitchen","cuisine"],
    "travel":    ["travel","wanderlust","explore","adventure","trip","destination","vacation","journey"],
    "fashion":   ["style","outfit","fashion","ootd","clothes","brand","wear","trend","look","designer"],
    "beauty":    ["makeup","skincare","beauty","glow","cosmetics","skin","hair","routine"],
    "tech":      ["tech","coding","software","developer","programming","ai","gadget","innovation","startup"],
    "lifestyle": ["life","motivation","mindset","goals","success","positivity","wellness","balance","growth"],
}

def detect_niche_from_product(product_desc):
    """Auto-detect niche from brand description using keyword overlap."""
    desc_lower = product_desc.lower()
    scores = {}
    for niche, keywords in CATEGORY_KEYWORDS.items():
        scores[niche] = sum(1 for kw in keywords if kw in desc_lower)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "lifestyle"

def detect_category(text):
    text_lower = text.lower()
    scores = {cat: sum(1 for kw in kws if kw in text_lower) for cat, kws in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "lifestyle"

def follower_score(actual, target, tolerance_pct):
    """Score 0-100: how close follower count is to target."""
    diff_pct = abs(actual - target) / max(target, 1)
    max_diff = tolerance_pct / 100
    if diff_pct > max_diff:
        return 0.0
    return round((1 - diff_pct / max_diff) * 100, 1)

def engagement_rate(avg_likes, followers):
    if followers == 0:
        return 0
    return round((avg_likes / followers) * 100, 2)

def get_hashtag_usernames(niche, region, limit=20):
    """Scrape usernames from hashtag feeds."""
    L = instaloader.Instaloader()
    hashtags = NICHE_HASHTAGS.get(niche, ["lifestyle"])[:2]
    hashtags += REGION_HASHTAGS.get(region, [])[:1]
    usernames = set()
    for tag in hashtags:
        try:
            for post in instaloader.Hashtag.from_name(L.context, tag).get_posts():
                usernames.add(post.owner_username)
                if len(usernames) >= limit:
                    break
            time.sleep(1.5)
        except Exception:
            continue
    return list(usernames)

def scrape_profile(username):
    """Scrape a single Instagram profile."""
    L = instaloader.Instaloader()
    try:
        profile = instaloader.Profile.from_username(L.context, username)
        bio = profile.biography or ""
        followers = profile.followers
        captions = []
        likes_list = []
        count = 0
        for post in profile.get_posts():
            if count >= 12:
                break
            if post.caption:
                captions.append(post.caption[:200])
            likes_list.append(post.likes)
            count += 1
        avg_likes = int(np.mean(likes_list)) if likes_list else 0
        full_text = bio + " " + " ".join(captions)
        full_text = re.sub(r'[^\w\s]', ' ', full_text)
        category = detect_category(full_text)
        return {
            "username": username,
            "bio": bio[:220],
            "captions_preview": captions[:2],
            "follower_count": followers,
            "avg_likes": avg_likes,
            "engagement_rate": engagement_rate(avg_likes, followers),
            "category": category,
            "full_text": full_text[:2000],
        }
    except Exception:
        return None

def compute_nlp_match(brand_desc, influencer_text):
    brand_vec = model.encode([brand_desc])
    inf_vec   = model.encode([influencer_text])
    score = cosine_similarity(brand_vec, inf_vec)[0][0]
    return round(float(score) * 100, 1)

def composite_score(nlp_match, follower_sc, avg_likes, rank_by):
    """Weighted composite score based on user ranking preferences."""
    weights = {"nlp": 0.5, "followers": 0.3, "views": 0.2}
    if "engagement" in rank_by:
        weights = {"nlp": 0.4, "followers": 0.2, "views": 0.2, "engagement": 0.2}
    if "followers" not in rank_by:
        weights["nlp"] += 0.15
        weights["followers"] = 0.05
    # Normalize avg_likes to 0-100 scale (cap at 100K)
    views_score = min(avg_likes / 1000, 100)
    score = (
        nlp_match       * weights["nlp"] +
        follower_sc     * weights["followers"] +
        views_score     * weights["views"]
    )
    return round(score, 1)

@app.route("/api/match", methods=["POST"])
def match_influencers():
    data = request.json
    brand_description = data.get("brand_description", "")
    target_followers  = int(data.get("target_followers", 10000))
    tolerance_pct     = int(data.get("tolerance_pct", 50))   # ±50% default
    region            = data.get("region", "English (Global)")
    niche             = data.get("niche", "auto")
    rank_by           = data.get("rank_by", ["followers", "views"])  # list

    if not brand_description:
        return jsonify({"error": "brand_description is required"}), 400

    # Auto-detect niche if not set
    if niche == "auto" or not niche:
        niche = detect_niche_from_product(brand_description)

    # Step 1: discover usernames from hashtags
    usernames = get_hashtag_usernames(niche, region, limit=25)

    # Step 2: scrape & score each profile
    results = []
    for username in usernames:
        profile = scrape_profile(username)
        if not profile:
            continue
        follower_sc = follower_score(profile["follower_count"], target_followers, tolerance_pct)
        if follower_sc == 0:
            continue  # outside tolerance range, skip
        nlp_match   = compute_nlp_match(brand_description, profile["full_text"])
        comp_score  = composite_score(nlp_match, follower_sc, profile["avg_likes"], rank_by)
        profile["nlp_match"]      = nlp_match
        profile["follower_score"] = follower_sc
        profile["composite_score"] = comp_score
        results.append(profile)
        time.sleep(0.8)  # rate limit protection

    # Sort by composite score descending
    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return jsonify({"niche_detected": niche, "results": results[:15]})

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
