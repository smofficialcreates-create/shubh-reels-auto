"""Content series: Repo of the Day (real GitHub projects), Paper in Plain Words (arXiv), plus Prompt Lab,
Career Move and Myth Check from a hand-written topic bank. Every fetch can fail; the caller then falls back
to the normal reel, so a day is never skipped."""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
import xml.etree.ElementTree as ET

import requests

from . import safety
from .research import Candidate

NAMES = {"repo": "REPO OF THE DAY", "paper": "PAPER IN PLAIN WORDS", "prompt": "PROMPT LAB",
         "career": "CAREER MOVE", "myth": "MYTH CHECK", "interview": "INTERVIEW DRILL", "email": "EMAIL FIX", "study": "STUDY HACK", "news": "AI UPDATE"}
LEAD = {"repo": "repo", "prompt": "chat", "paper": None, "career": None, "myth": None, "interview": None, "email": None, "study": None, "news": "headline"}   # first scene rule
UA = {"User-Agent": "shubh-reels/1.0"}

GH_QUERIES = ["productivity", "automation", "note-taking", "learning", "interview", "resume", "ai-tools", "awesome-list",
              "ocr", "pdf", "markdown", "education", "self-hosted", "study", "personal-knowledge-management", "no-code"]
BLOCK_WORDS = re.compile(r"crack|keygen|hack|exploit|pentest|malware|ransom|nsfw|porn|adult|casino|gambl|betting|trading|crypto|"
                         r"bitcoin|torrent|bypass|cheat|stealer|ddos|jailbreak|uncensored|downloader|spyware|phish|bot ?farm|"
                         r"scrap(er|ing)|surveillance|deepfake|undress", re.I)
ARXIV = ("http://export.arxiv.org/api/query?search_query=cat:cs.AI+OR+cat:cs.CL+OR+cat:cs.HC+OR+cat:cs.LG"
         "&sortBy=submittedDate&sortOrder=descending&max_results=60")
PAPER_WORDS = re.compile(r"\b(prompt\w*|assistant\w*|students?|learning|writing|workflow\w*|productivity|users?|human\w*|"
                         r"memory|reasoning|agents?|teach\w*|education\w*|work)\b", re.I)


def _log(msg: str):
    print(f"[series] {msg}", file=sys.stderr)


# ------------------------------------------------------------------ schedule
def series_for(today: dt.date, path: str = "data/series_schedule.json", mode: str = "series") -> str:
    if (mode or "series").lower() in ("off", "0", "false", "no"):
        return ""
    try:
        cfg = json.load(open(path))
    except (OSError, ValueError):
        return ""
    rot, every = cfg.get("rotation") or [], int(cfg.get("every") or 0)
    if rot and every:
        n = today.toordinal()
        sid = rot[(n // every) % len(rot)] if n % every == 0 else ""
    else:
        sid = (cfg.get("days") or {}).get(str(today.weekday()), "")
    return sid if sid in NAMES else ""


def used_keys(history: list[dict]) -> set[str]:
    return {h.get("source_key") for h in history if h.get("source_key")}


# ------------------------------------------------------------------ GitHub
def _gh_headers(cfg, raw: bool = False) -> dict:
    h = {**UA, "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json"}
    tok = getattr(cfg, "gh_token", "")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def repo_ok(r: dict) -> bool:
    name, desc = str(r.get("name") or ""), str(r.get("description") or "")
    lic = (r.get("license") or {}).get("spdx_id")
    if r.get("fork") or r.get("archived") or r.get("disabled") or r.get("private"):
        return False
    if not lic or lic in ("NOASSERTION", "NONE"):
        return False
    if len(desc) < 20 or re.search(r"\d", name):
        return False
    if BLOCK_WORDS.search(name + " " + desc + " " + " ".join(r.get("topics") or [])):
        return False
    if safety.check_text("repo", name + " " + desc):
        return False
    return True


def clean_readme(text: str, limit: int = 3500) -> str:
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[#>*_`|]+", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return t[:limit].rsplit(" ", 1)[0] if len(t) > limit else t


def repo_plan(r: dict, readme: str, today: dt.date) -> dict | None:
    body = clean_readme(readme)
    if len(body) < 600:
        return None
    full, short = r["full_name"], r["name"]
    lic = (r.get("license") or {}).get("spdx_id", "")
    lang = r.get("language") or ""
    facts = (f"REPO FACTS (verified): short name: {short}. Description: {r['description'].strip()}. "
             f"Main language: {lang or 'not stated'}. License: {lic}.\nREADME:\n")
    pushed = str(r.get("pushed_at") or "")[:10] or today.isoformat()
    try:
        age = max(0.0, (today - dt.date.fromisoformat(pushed)).days)
    except ValueError:
        age = 0.0
    cand = Candidate(0, full, r.get("html_url") or f"https://github.com/{full}", "GitHub", pushed, age,
                     r["description"][:240], int(r.get("stargazers_count") or 0))
    tags = [x for x in (lang, lic) if x][:2]
    return {"mode": "source", "cand": cand, "category": "underrated_tools", "scores": {}, "total": 0,
            "angle": "Repo of the Day: explain what this open source project does, who it helps and how it makes a task faster",
            "excerpt": facts + body, "series_id": "repo", "source_key": full.lower(),
            "repo": {"name": full, "short": short, "what": r["description"].strip()[:120], "tags": tags}}


def github_plans(cfg, history: list[dict], today: dt.date, want: int = 2, session=None) -> list[dict]:
    get = (session or requests).get
    rng = random.Random(today.toordinal() * 7 + 3)
    qs = rng.sample(GH_QUERIES, 3)
    seen, pool = used_keys(history), []
    since = (today - dt.timedelta(days=240)).isoformat()
    for q in qs:
        url = f"https://api.github.com/search/repositories?q=topic:{q}+stars:300..40000+pushed:>{since}&sort=stars&order=desc&per_page=30&page={rng.randint(1, 3)}"
        try:
            r = get(url, headers=_gh_headers(cfg), timeout=20)
            r.raise_for_status()
            items = r.json().get("items", [])
        except (requests.RequestException, ValueError) as e:
            _log(f"github search failed: {type(e).__name__}")
            continue
        pool += [i for i in items if repo_ok(i) and i["full_name"].lower() not in seen]
    uniq = {i["full_name"]: i for i in pool}
    items = list(uniq.values())
    rng.shuffle(items)
    plans = []
    for it in items[:8]:
        try:
            rr = get(f"https://api.github.com/repos/{it['full_name']}/readme", headers=_gh_headers(cfg, raw=True), timeout=20)
            rr.raise_for_status()
        except requests.RequestException as e:
            _log(f"readme failed: {type(e).__name__}")
            continue
        p = repo_plan(it, rr.text, today)
        if p:
            plans.append(p)
        if len(plans) >= want:
            break
    return plans


# ------------------------------------------------------------------ arXiv
def parse_arxiv(xml_text: str) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for e in root.findall("a:entry", ns):
        title = re.sub(r"\s+", " ", (e.findtext("a:title", "", ns) or "")).strip()
        abstract = re.sub(r"\s+", " ", (e.findtext("a:summary", "", ns) or "")).strip()
        link = (e.findtext("a:id", "", ns) or "").strip()
        out.append({"title": title, "abstract": abstract, "url": link, "id": link.rsplit("/abs/", 1)[-1],
                    "published": (e.findtext("a:published", "", ns) or "")[:10]})
    return out


def paper_plans(history: list[dict], today: dt.date, want: int = 2, xml_text: str | None = None) -> list[dict]:
    if xml_text is None:
        try:
            r = requests.get(ARXIV, headers=UA, timeout=25)
            r.raise_for_status()
            xml_text = r.text
        except requests.RequestException as e:
            _log(f"arxiv failed: {type(e).__name__}")
            return []
    seen = used_keys(history)
    plans = []
    for p in parse_arxiv(xml_text):
        text = p["title"] + " " + p["abstract"]
        if p["id"] in seen or len(p["abstract"]) < 600 or len(PAPER_WORDS.findall(text)) < 3:
            continue
        if BLOCK_WORDS.search(text) or safety.check_text("paper", p["title"]):
            continue
        try:
            age = max(0.0, (today - dt.date.fromisoformat(p["published"])).days)
        except ValueError:
            age = 0.0
        cand = Candidate(0, p["title"], p["url"], "arXiv preprint", p["published"], age, p["abstract"][:240], 0)
        plans.append({"mode": "source", "cand": cand, "category": "research_findings", "scores": {}, "total": 0,
                      "angle": "Paper in Plain Words: what researchers tried, what they report, why it could matter, and the limit",
                      "excerpt": f"TITLE: {p['title']}\nABSTRACT: {p['abstract']}", "series_id": "paper", "source_key": p["id"]})
        if len(plans) >= want:
            break
    return plans


# ------------------------------------------------------------------ hand-written series
def topic_plans(sid: str, history: list[dict], today: dt.date, path: str = "data/series_topics.json", want: int = 2) -> list[dict]:
    try:
        bank = [t for t in json.load(open(path)) if t.get("series") == sid]
    except (OSError, ValueError):
        return []
    order = {h.get("source_key"): i for i, h in enumerate(history) if h.get("source_key")}
    bank.sort(key=lambda t: (order.get(t["title"], -1), t["title"]))      # unused first, then longest ago
    top = bank[: max(want, 3)]
    random.Random(today.toordinal()).shuffle(top)
    return [{"mode": "explainer", "entry": t, "pillar": t["category"], "seed": t["title"], "category": t["category"],
             "series_id": sid, "source_key": t["title"]} for t in top[:want]]


# ------------------------------------------------------------------ entry point
def plans_for(cfg, history: list[dict], today: dt.date, mode: str = "series") -> list[dict]:
    sid = series_for(today, mode=mode)
    if not sid:
        return []
    try:
        if sid == "repo":
            return github_plans(cfg, history, today)
        if sid == "paper":
            return paper_plans(history, today)
        return topic_plans(sid, history, today)
    except Exception as e:  # noqa: BLE001 - a series failure must never stop the daily post
        _log(f"{sid} plans failed: {type(e).__name__}: {str(e)[:100]}")
        return []
