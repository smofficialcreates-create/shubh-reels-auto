"""Settings come from environment variables (GitHub Actions secrets / variables)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


@dataclass
class Config:
    groq_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "openai/gpt-oss-120b"))
    gemini_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-flash-lite-latest"))
    voice: str = field(default_factory=lambda: _env("KOKORO_VOICE", "am_adam"))
    speed: float = field(default_factory=lambda: float(_env("KOKORO_SPEED", "0.98")))
    model_dir: str = field(default_factory=lambda: _env("KOKORO_DIR", os.path.expanduser("~/.cache/kokoro")))
    ig_user_id: str = field(default_factory=lambda: _env("IG_USER_ID"))
    ig_token: str = field(default_factory=lambda: _env("IG_ACCESS_TOKEN"))
    graph_host: str = field(default_factory=lambda: _env("IG_GRAPH_HOST", "graph.instagram.com"))
    graph_version: str = field(default_factory=lambda: _env("IG_GRAPH_VERSION", "v23.0"))
    post_at: str = field(default_factory=lambda: _env("POST_AT_IST", "20:00"))    # e.g. 19:30, India time
    reel_format: str = field(default_factory=lambda: _env("REEL_FORMAT", "short"))   # short | long | alternate
    reel_lang: str = field(default_factory=lambda: _env("REEL_LANG", "en"))   # en | hi | alternate | auto
    voice_hi: str = field(default_factory=lambda: _env("KOKORO_VOICE_HI", "hm_omega"))
    speed_hi: float = field(default_factory=lambda: float(_env("KOKORO_SPEED_HI", "1.0")))
    hi_engine: str = field(default_factory=lambda: _env("HI_VOICE_ENGINE", "edge"))      # edge | kokoro
    edge_voice: str = field(default_factory=lambda: _env("EDGE_VOICE", "hi-IN-ArjunNeural"))
    edge_rate: str = field(default_factory=lambda: _env("EDGE_RATE", "+0%"))
    edge_pitch: str = field(default_factory=lambda: _env("EDGE_PITCH", "+0Hz"))          # natural, untouched
    hi_strict: bool = field(default_factory=lambda: bool(_env("HI_STRICT", "")))   # test runs: fail loudly instead of falling back to English
    content_mode: str = field(default_factory=lambda: _env("CONTENT_MODE", "ai_news"))   # ai_news | classic
    series_mode: str = field(default_factory=lambda: _env("SERIES_MODE", "off"))   # series | off: scheduled content series
    keyword_dm: str = field(default_factory=lambda: _env("KEYWORD_DM", "on"))   # on | off: comment-keyword rewards
    repo: str = field(default_factory=lambda: _env("GITHUB_REPOSITORY"))
    gh_token: str = field(default_factory=lambda: _env("GITHUB_TOKEN"))
    publish_mode: str = field(default_factory=lambda: _env("PUBLISH_MODE", "auto"))   # auto | dry
    reel_format: str = field(default_factory=lambda: _env("REEL_FORMAT", "short"))   # short | long | alternate
    character: str = "assets/puppet"

    @property
    def can_publish(self) -> bool:
        return (self.publish_mode != "dry" and bool(self.ig_user_id and self.ig_token
                and self.repo and self.gh_token))
