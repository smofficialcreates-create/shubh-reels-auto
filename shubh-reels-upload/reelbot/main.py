"""Entry point: script -> voice -> video -> (optional) Instagram.

python -m reelbot.main                  # real run (needs secrets)
python -m reelbot.main --sample --fake-tts --no-publish --max-seconds 8   # offline smoke test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

from . import brand, cover, editor, publish, script_gen, series, tts
from .config import Config
from .sample import SAMPLE
from .puppet import Shubh as Mascot


def load_history(path="data/history.json") -> list[dict]:
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def make_voice(cfg: Config, script: dict, fake: bool = False):
    """Narration for a script. Hindi reels read the Devanagari lines with a Hindi voice."""
    texts = brand.spoken(script)
    if brand.is_hi(script):
        if fake:
            return tts.synth_fake(texts)
        if cfg.hi_engine == "edge":
            speech = brand.speech(script) if script.get("speech") else None
            for v in dict.fromkeys([cfg.edge_voice, "hi-IN-MadhurNeural", "en-IN-PrabhatNeural"]):
                if v.startswith("hi-") and speech is None:
                    continue                          # Hindi voices need the Devanagari lines
                try:
                    return tts.synth_edge(texts, v, cfg.edge_rate, cfg.edge_pitch, speech=speech if v.startswith("hi-") else None)
                except Exception as e:  # noqa: BLE001
                    print(f"edge voice {v} failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            if not script.get("speech"):
                raise RuntimeError("no edge voice worked")
        return tts.synth_voice(texts, cfg.voice_hi, cfg.speed_hi, cfg.model_dir, speech=brand.speech(script))
    return tts.synth_fake(texts) if fake else tts.synth_voice(texts, cfg.voice, cfg.speed, cfg.model_dir)


def save_script(script: dict, media_id: str, folder: str = "data/scripts") -> None:
    """Keep what the weekly carousel and the growth report need (small, no research logs)."""
    keep = ("topic", "category", "series", "episode", "format", "hook", "hook_focus", "hook_mechanism", "sentences", "scenes",
            "cta", "takeaway", "caption", "first_comment", "cover_text", "emphasis", "cta_style", "keyword", "reward_text", "teaser", "lang", "speech", "series_id", "repo")
    os.makedirs(folder, exist_ok=True)
    rec = {k: script.get(k) for k in keep}
    rec["media_id"] = media_id
    rec["date"] = dt.date.today().isoformat()
    json.dump(rec, open(os.path.join(folder, f"{rec['date']}-{media_id}.json"), "w"), indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="use the built-in script, no LLM")
    ap.add_argument("--fake-tts", action="store_true", help="offline stand-in voice (tests only)")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args(argv)

    cfg = Config()
    os.makedirs(args.out_dir, exist_ok=True)
    history = load_history()
    t0 = time.time()
    today_ist = dt.datetime.now(publish.IST).date()
    if (not args.sample and cfg.can_publish and os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
            and any(str(h.get("posted_at") or "")[:10] == today_ist.isoformat() for h in history)):
        print(f"already posted today ({today_ist}, India time); nothing to do")
        return 0

    script = dict(SAMPLE) if args.sample else script_gen.generate(cfg, history, today=today_ist)
    if not args.sample:
        series.assign(script, history)
    json.dump(script, open(os.path.join(args.out_dir, "script.json"), "w"), indent=2)
    print(f"topic: {script['topic']}  (hook score {script.get('hook_score', 'n/a')})")

    try:
        nar = make_voice(cfg, script, args.fake_tts)
    except Exception as e:  # noqa: BLE001
        if not brand.is_hi(script) or cfg.hi_strict:
            raise
        print(f"Hindi voice failed ({type(e).__name__}: {str(e)[:160]}); making today's reel in English instead")
        script = script_gen.generate(cfg, history, lang="en")
        series.assign(script, history)
        json.dump(script, open(os.path.join(args.out_dir, "script.json"), "w"), indent=2)
        nar = make_voice(cfg, script, args.fake_tts)
    total = len(nar.audio) / nar.sr
    print(f"voice: {total:.1f}s")
    limit = 55 if script.get("format") == "short" else 85
    if total > limit and not args.sample:
        print(f"narration is {total:.0f}s, longer than {limit}s; switching to a backup lesson so today still posts")
        script = script_gen.backup_script(history, dt.date.today(), script.get("format") or "long")
        series.assign(script, history)
        json.dump(script, open(os.path.join(args.out_dir, "script.json"), "w"), indent=2)
        nar = make_voice(cfg, script, args.fake_tts)
        total = len(nar.audio) / nar.sr
        print(f"voice: {total:.1f}s")
    if total > 88:
        print("::error::narration longer than 88s; Instagram reels allow 90s. Skipping.")
        return 1

    stage = Mascot(cfg.character)
    video = os.path.join(args.out_dir, "reel.mp4")
    info = editor.render_reel(script, nar, stage, video, os.path.join(args.out_dir, "work"),
                              tag=script.get("tag", "AI TOOL TIP"), max_seconds=args.max_seconds)
    caption = script_gen.build_caption(script)
    open(os.path.join(args.out_dir, "caption.txt"), "w").write(caption)
    cover_path = cover.render_cover(script, stage, os.path.join(args.out_dir, "cover.jpg"))
    json.dump({"topic": script["topic"], "category": script.get("category"), "mode": script.get("mode"),
               "source": script.get("source"), "hook": script["hook"], "hook_mechanism": script.get("hook_mechanism"),
               "takeaway": script.get("takeaway"), "quality": script.get("quality"), "topic_scores": script.get("topic_scores"),
               "research": script.get("research")}, open(os.path.join(args.out_dir, "research.json"), "w"), indent=2, default=str)
    print(f"rendered {info['frames']} frames in {time.time() - t0:.0f}s -> {video}")

    if args.no_publish or args.sample or not cfg.can_publish:
        why = "dry run" if (args.no_publish or args.sample) else "publishing not configured (missing secrets)"
        print(f"not posting: {why}. The video is in {args.out_dir}/ (also uploaded as a workflow artifact).")
        return 0

    if cfg.post_at:
        publish.wait_until(cfg.post_at)
    urls = publish.push_media(cfg, video, cover_path)
    result = publish.publish_reel(cfg, urls["video"], caption, urls["cover"])
    print("published:", result)
    if script.get("first_comment"):
        publish.post_comment(cfg, result["id"], script["first_comment"])
    history.append({"date": today_ist.isoformat(), "topic": script["topic"], "category": script.get("category"),
                    "hook": script["hook"], "format": script.get("format"), "hook_mechanism": script.get("hook_mechanism"),
                    "lang": script.get("lang") or "en", "cta_type": script.get("cta_type"), "cta_style": script.get("cta_style") or "question",
                    "keyword": script.get("keyword") or None, "promise": script.get("teaser") or None, "words": len(" ".join(brand.spoken(script)).split()),
                    "source_url": (script.get("source") or {}).get("url"),
                    "mode": script.get("mode"), "quality": (script.get("quality") or {}).get("total"),
                    "series": script.get("series"), "episode": script.get("episode"),
                    "series_id": script.get("series_id"), "source_key": script.get("source_key"),
                    "posted_at": dt.datetime.now(publish.IST).isoformat(timespec="minutes"),
                    "media_id": result["id"]})
    save_script(script, result["id"])
    json.dump(history[-200:], open("data/history.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
