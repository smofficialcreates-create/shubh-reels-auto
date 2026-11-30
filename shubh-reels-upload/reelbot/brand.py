"""Fixed brand lines spoken in every reel."""
INTRO = "I'm Shubh. Let's upgrade how you think, work and grow."
OUTRO = "Follow for more smart ways to work."


OUTRO_SHORT = "I'm Shubh. Follow for more."   # short reels: name goes last, payoff comes first


OUTRO_SHORT_HI = "Main Shubh hoon. Aise aur tips ke liye follow karo."
OUTRO_HI_SPEECH_DEV = "मैं शुभ हूँ। ऐसे और टिप्स के लिए फ़ॉलो करो।"
OUTRO_HI_SPEECH_MIXED = "मैं शुभ हूँ। ऐसे और tips के लिए follow करो।"     # English words stay English for the bilingual voice


def is_hi(script: dict) -> bool:
    return script.get("lang") == "hi"


def hi_outro_speech() -> str:
    import os
    return OUTRO_HI_SPEECH_DEV if os.getenv("HI_VOICE_ENGINE") == "kokoro" else OUTRO_HI_SPEECH_MIXED


def speech(script: dict) -> list[str]:
    """Lines for the voice, parallel to spoken(): Devanagari for Hindi reels (the on-screen text stays Hinglish)."""
    sp = script.get("speech") or {}
    lines = [sp["hook"]] + list(sp["sentences"]) + [sp["cta"], hi_outro_speech()]
    if has_loop(script) and sp.get("loop_line"):
        lines.append(sp["loop_line"])
    return lines


def outro_short(script: dict) -> str:
    if is_hi(script):
        return OUTRO_SHORT_HI
    t = script.get("teaser")
    return f"I'm Shubh. Tomorrow: {t}. Follow so you don't miss it." if t else OUTRO_SHORT


def is_short(script: dict) -> bool:
    return script.get("format") == "short"


def spoken(script: dict) -> list[str]:
    """Every spoken line in order: hook, intro, body, closing line, outro.
    The hook comes first so the first two seconds are the scroll-stopper; Shubh introduces himself right after it."""
    if not script.get("with_brand", True):
        return [script["hook"]] + script["sentences"] + [script["cta"]]
    if is_short(script):                       # short reel: payoff first, the name comes last
        return [script["hook"]] + script["sentences"] + [script["cta"], outro_short(script)] + ([script["loop_line"]] if has_loop(script) else [])
    return [script["hook"], INTRO] + script["sentences"] + [script["cta"], OUTRO]


def offset(script: dict) -> int:
    """1 when the intro is spoken right after the hook (long reels only)."""
    return 1 if script.get("with_brand", True) and not is_short(script) else 0


def has_loop(script: dict) -> bool:
    return is_short(script) and bool(script.get("loop_line")) and script.get("with_brand", True)


def has_outro(script: dict) -> bool:
    return bool(script.get("with_brand", True))


def say(text: str) -> str:
    """Text as the voice should read it. 'Shubh' is one word (rhymes with 'boob'),
    never the letters S-H-U-B-H."""
    import re
    return re.sub(r"\bShubh\b", "Shoob", text)
