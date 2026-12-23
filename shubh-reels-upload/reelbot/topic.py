"""Pick what to talk about: score real, current stories on the six-criterion rubric.

The model rates each criterion 0-10; the weighted total is computed here, in code, so a
model cannot simply declare a favourite. Category rotation keeps the feed varied.
"""
from __future__ import annotations

import datetime as dt
import json
import sys

from . import llm, safety
from .config import Config
from .research import Candidate

EVERGREEN = [
    "ai_discoveries", "practical_ai_tutorials", "career_skills", "productivity_methods", "psychology_learning",
    "business_insights", "underrated_tools", "myths_vs_reality", "research_findings", "step_by_step_workflows",
]
NEWS = ["model_release", "new_capability", "research", "experiment", "headline", "ai_progress", "tool_launch"]
CATEGORIES = EVERGREEN + NEWS
NEWS_LABEL = {"model_release": "MODEL RELEASE", "new_capability": "NEW CAPABILITY", "research": "RESEARCH", "experiment": "EXPERIMENT",
              "headline": "HEADLINE", "ai_progress": "AI PROGRESS", "tool_launch": "NEW TOOL"}
NEWS_WEIGHTS = {"audience": 20, "curiosity": 20, "practical": 15, "timeliness": 25, "originality": 10, "story": 10}
NEWS_MIN_TOTAL = 60
WEIGHTS = {"audience": 20, "curiosity": 20, "practical": 20, "timeliness": 15, "originality": 15, "story": 10}
MIN_TOTAL = 62

SELECT_SYSTEM = """You are the topic scout for SHUBH, an Instagram Reels brand about AI tools, productivity and career skills.
Audience: students, young professionals, creators and entrepreneurs who are smart but not technical.
Brand: intelligent, modern, practical, curiosity-driven. Not generic motivation, not hype.

You get a list of REAL recent stories (id, title, publisher, age in days, snippet). Choose up to 8 that could become a genuinely useful 30-second reel.
A story qualifies only if it teaches something useful, reveals something surprising, solves a real problem, gives a practical advantage or explains an important development. Trending is not the same as valuable: skip developer-only tools and code topics (anything a student who does not code cannot use tomorrow), skip gossip, funding rounds, politics, hardware specs, and developer-only topics (code, servers, CI pipelines, command lines): a non-coder student must be able to use the idea tomorrow. Skip anything the viewer cannot use or learn from.
Rate each chosen story 0-10 on: audience (relevance), curiosity (stopping power), practical (value to the viewer), timeliness (is there a reason to post it now), originality (fresh angle), story (storytelling potential). Be harsh; most stories deserve 4-6. Give audience and practical 3 or less to security incidents, privacy lawsuits, child products, platform policy fights, hardware and anything a student cannot act on tomorrow.
Give each a category from the list given, and one sentence "angle": what the viewer will be able to do or understand after the reel.
Reply with JSON only: {"ranked": [{"id": 1, "category": "...", "angle": "...", "scores": {"audience": 0, "curiosity": 0, "practical": 0, "timeliness": 0, "originality": 0, "story": 0}, "reject_reason": ""}]}"""


NEWS_SELECT_SYSTEM = """You are the news editor for SHUBH, an Instagram Reels channel that reports what is happening in the AI world: new model releases, new capabilities, research work, experiments, headlines and progress.
Audience: curious students, young professionals and creators who follow AI but are not engineers. Tone: calm, precise, no hype.

You get REAL recent stories (id, title, publisher, age in days, snippet). Choose up to 8 that make a strong 30-second AI update.
Good: a model or product release, a new capability or demo, a research result or experiment (including papers), a notable benchmark or milestone, a major industry headline that changes what AI can do or who can use it.
Skip: funding rounds and valuations, lawsuits, politics and regulation gossip, stock prices, hardware specs, opinion pieces, listicles, rumours, security incidents, anything that is not about AI.
Prefer stories from the last two days. Rate each chosen story 0-10 on: audience (how interesting to AI-curious people), curiosity (stopping power), practical (what it means or lets people do), timeliness (is it fresh news today), originality (not the story everyone told), story (easy to explain in 30 seconds). Be harsh; most stories deserve 4-6.
Give each a category from the list given, and one sentence "angle": what the viewer will understand after the reel.
Reply with JSON only: {"ranked": [{"id": 1, "category": "...", "angle": "...", "scores": {"audience": 0, "curiosity": 0, "practical": 0, "timeliness": 0, "originality": 0, "story": 0}, "reject_reason": ""}]}"""


def total_score(scores: dict, weights: dict | None = None) -> float:
    w = weights or WEIGHTS
    return round(sum(w[k] * max(0.0, min(10.0, float(scores.get(k, 0)))) / 10.0 for k in w), 1)


def _strategy() -> dict:
    try:
        st = json.load(open("data/strategy.json"))
        return st if st.get("level") in ("early", "reliable") else {}
    except (OSError, json.JSONDecodeError):
        return {}


def category_bonus(category: str, history: list[dict]) -> float:
    st = _strategy()
    return _rotation_bonus(category, history) + (4.0 if category in st.get("prefer_categories", []) else 0.0) \
        - (6.0 if category in st.get("avoid_categories", []) else 0.0)


def _rotation_bonus(category: str, history: list[dict]) -> float:
    """+ for a category not used lately, - for one used in the last two reels."""
    recent = [h.get("category") for h in history[-8:] if h.get("category")]
    if not recent:
        return 0.0
    last2 = recent[-2:]
    if category in last2:
        return -8.0
    return 6.0 if category not in recent else 0.0


def choose(cfg: Config, cands: list[Candidate], history: list[dict], today: dt.date | None = None, news: bool = False) -> list[dict]:
    """Ranked picks: [{candidate, category, angle, scores, total}], best first, only those above the bar."""
    if not cands:
        return []
    past = [h.get("topic", "") for h in history][-40:]
    fresh = [c for c in cands if not safety.too_similar(c.title, past, 0.5)
             and c.url not in {h.get("source_url") or (h.get("source") or {}).get("url") for h in history}]
    if not fresh:
        return []
    by_id = {c.id: c for c in fresh}
    cats, weights, floor = (NEWS, NEWS_WEIGHTS, NEWS_MIN_TOTAL) if news else (EVERGREEN, WEIGHTS, MIN_TOTAL)
    user = (f"Today: {(today or dt.date.today()).isoformat()}\nCategories: {', '.join(cats)}\n"
            f"Recent reels, avoid repeating their topics or categories: "
            f"{json.dumps([(h.get('topic'), h.get('category')) for h in history[-12:]])}\n"
            f"Stories: {json.dumps([c.brief() for c in fresh[:25]])}")
    try:
        raw = llm.chat_json(cfg, NEWS_SELECT_SYSTEM if news else SELECT_SYSTEM, user, temperature=0.3)
    except Exception as e:  # noqa: BLE001
        print(f"[topic] scoring unavailable ({type(e).__name__}); using evergreen mode", file=sys.stderr)
        return []
    ranked = []
    for r in raw.get("ranked", []):
        try:
            c = by_id[int(r["id"])]
            cat = r.get("category")
            if cat not in cats:
                continue
            base = total_score(r["scores"], weights)
        except (KeyError, ValueError, TypeError):
            continue
        total = round(base + category_bonus(cat, history), 1)
        sc = r["scores"]
        if float(sc.get("audience", 0)) < 6 or float(sc.get("practical", 0)) < (4 if news else 6):      # off-niche or nothing to take from it
            continue
        if base >= floor and total >= floor and not r.get("reject_reason"):
            ranked.append({"candidate": c, "category": cat, "angle": str(r.get("angle", ""))[:240],
                           "scores": r["scores"], "base": base, "total": total})
    ranked.sort(key=lambda x: -x["total"])
    return ranked


def evergreen_category(history: list[dict], today: dt.date | None = None) -> str:
    """Least recently used category for the evergreen fallback."""
    last_used = {c: -1 for c in EVERGREEN}
    for i, h in enumerate(history):
        if h.get("category") in last_used:
            last_used[h["category"]] = i
    order = sorted(EVERGREEN, key=lambda c: (last_used[c], EVERGREEN.index(c)))
    return order[0]
