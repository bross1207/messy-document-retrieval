"""Settings: read from the environment, with .env in the project folder as defaults."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    """KEY=value lines; real environment variables win. Comments after ' #' are dropped."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _path(name: str, default: str) -> Path:
    p = Path(os.path.expanduser(os.environ.get(name) or default))
    return p if p.is_absolute() else ROOT / p


@dataclass
class Settings:
    llm_base_url: str = "http://localhost:11434/v1"
    embed_base_url: str = "http://localhost:11434/v1"
    api_key: str = "local"
    model: str = "qwen3.8:27b"
    embed_model: str = "nomic-embed-text"      # "" = keyword search only
    judge_model: str = "gemma4:12b"            # grades answers in evals; a different family from `model`
    judge_base_url: str = ""                   # "" = the same server as the answer model
    judge_think: str = "none"                  # how much the judge reasons before its verdict: none, low, medium, high
    reasoning_effort: str = ""                 # set on a client's own copy of the settings; "" = go by no_think
    embed_query_prefix: str = ""
    embed_doc_prefix: str = ""
    no_think: bool = True
    temperature: float = 0.0
    max_output_tokens: int = 700
    timeout: float = 300.0
    top_k: int = 6
    candidates: int = 20                       # how many each search method contributes
    max_per_doc: int = 3
    chunk_words: int = 160
    corpus_dir: Path = field(default_factory=lambda: ROOT / "corpus")
    index_dir: Path = field(default_factory=lambda: ROOT / "index")
    users_file: Path = field(default_factory=lambda: ROOT / "users.json")
    runboard: bool = True

    @property
    def index_path(self) -> Path:
        return self.index_dir / "docs.db"

    def groups_of(self, user: str) -> list:
        """The groups a user belongs to (users.json). Unknown users get none,
        so they see only documents that are open to everyone."""
        try:
            users = json.loads(self.users_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            users = {}
        return list((users.get(user) or {}).get("groups") or [])


def default_prefixes(model: str) -> tuple:
    """Some embedding models expect a task prefix on each text. nomic-embed-text
    is trained with these two; most others want none."""
    if "nomic-embed-text" in model and "v2" not in model:
        return "search_query: ", "search_document: "
    return "", ""


JUDGE_THINK = ("none", "low", "medium", "high")


def _judge_think(value: str) -> str:
    value = value.strip().lower()
    if value in ("0", "off", "false", "no"):
        return "none"
    if value not in JUDGE_THINK:
        raise ValueError(f"DOCQA_JUDGE_THINK is {value!r}; use one of: {', '.join(JUDGE_THINK)}")
    return value


def load() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.environ.get
    base = (env("DOCQA_LLM_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
    embed_model = env("DOCQA_EMBED_MODEL", "nomic-embed-text").strip()
    query_prefix, doc_prefix = default_prefixes(embed_model)
    return Settings(
        llm_base_url=base,
        embed_base_url=(env("DOCQA_EMBED_BASE_URL") or base).rstrip("/"),
        api_key=env("DOCQA_API_KEY") or "local",
        model=env("DOCQA_MODEL") or "qwen3.8:27b",
        embed_model=embed_model,
        judge_model=(env("DOCQA_JUDGE_MODEL") or "gemma4:12b").strip(),
        judge_base_url=(env("DOCQA_JUDGE_BASE_URL") or "").rstrip("/"),
        judge_think=_judge_think(env("DOCQA_JUDGE_THINK") or "none"),
        embed_query_prefix=env("DOCQA_EMBED_QUERY_PREFIX", query_prefix),
        embed_doc_prefix=env("DOCQA_EMBED_DOC_PREFIX", doc_prefix),
        no_think=_flag("DOCQA_NO_THINK", True),
        temperature=float(env("DOCQA_TEMPERATURE") or 0),
        max_output_tokens=int(env("DOCQA_MAX_TOKENS") or 700),
        timeout=float(env("DOCQA_TIMEOUT") or 300),
        top_k=int(env("DOCQA_TOP_K") or 6),
        candidates=int(env("DOCQA_CANDIDATES") or 20),
        max_per_doc=int(env("DOCQA_MAX_PER_DOC") or 3),
        chunk_words=int(env("DOCQA_CHUNK_WORDS") or 160),
        corpus_dir=_path("DOCQA_CORPUS_DIR", "corpus"),
        index_dir=_path("DOCQA_INDEX_DIR", "index"),
        users_file=_path("DOCQA_USERS_FILE", "users.json"),
        runboard=_flag("DOCQA_RUNBOARD", True),
    )
