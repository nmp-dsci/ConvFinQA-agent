"""Centralized configuration for the ConvFinQA project.

All environment variables consumed by `pydantic_agent.py`, `api_eval.py`,
`dspy_agent.py`, and `app.py` are declared here on a single `Settings`
class — validated, typed, and overridable via `~/.env` or process env vars.

Usage
-----
    from config import settings
    if settings.reuse_cache:
        ...
    api_key = settings.deepseek_api_key.get_secret_value()

Boolean env vars accept the conventional set {1, true, yes, on} (case-insensitive)
as truthy, with the inverse parsed as falsy by pydantic-settings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Populate os.environ from ~/.env *before* Settings() is instantiated.
# Several upstream libraries (notably dspy.LM) read DEEPSEEK_API_KEY directly
# from os.environ at construction time, so the env must be loaded first.
load_dotenv(Path.home() / ".env")

# ---- Artifact directory layout (single source of truth) -------------------
# All cached evaluation artifacts live under evaluation/, split by kind so the
# directory stops sprawling as new versions accumulate:
#   predictions/ — prediction CSVs + HTML + joined CSVs. Served by the API and
#                  consumed by REUSE_CACHE; this is the on-disk reproducibility
#                  cache that v1/v2/... accuracy reproduces from.
#   diagnostics/ — s7 harness stores: rules_*, rule_attempts_*, case_results_*,
#                  diagnostic_results_*, unresolved_cases_*.
# Anchored to the repo root so paths are stable regardless of the process cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = REPO_ROOT  # backwards-compatible alias
EVAL_ROOT = REPO_ROOT / "evaluation"
PREDICTIONS_DIR = EVAL_ROOT / "predictions"
DIAGNOSTICS_DIR = EVAL_ROOT / "diagnostics"
# Dataset and optimizer artifacts are repo content, not cwd-relative content.
# Anchoring them here is what lets the API, the CLIs, and the container all
# resolve the same files regardless of which directory the process started in.
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
# Archived pre-central MLflow store (read-only since 2026-09-21; tracking now
# goes to the central server, see `tracking/mlflow_log.py`) and the committed
# export the demo reads instead.
MLRUNS_DIR = REPO_ROOT / "mlruns"
MLFLOW_SNAPSHOT_PATH = EVAL_ROOT / "mlflow_snapshot.json"
# Run-trace store: per-turn stage IO for every serving and eval turn.
TRACES_DIR = REPO_ROOT / ".traces"


class Settings(BaseSettings):
    """Single source of truth for environment-driven configuration.

    Field name → env var mapping is automatic via pydantic-settings (uppercase).
    Add a new env var by declaring a typed field here; remove an old one by
    deleting the field and grepping for stragglers.
    """

    model_config = SettingsConfigDict(
        env_file=Path.home() / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate unrelated env vars in the shell / .env
        case_sensitive=False,
    )

    # ---- API keys ---------------------------------------------------------
    # Optional at boot, required at call time. A fresh clone — and the demo
    # container, which has no keys by construction — must import the whole
    # package, run the test suite, and serve every non-LLM route without one.
    # `require_deepseek_api_key()` is the single place that demands it, and it
    # raises only when an LLM call is actually about to happen.
    deepseek_api_key: SecretStr | None = None

    # An explicit override for the teacher's Agent SDK login, under its own
    # name rather than `CLAUDE_CODE_OAUTH_TOKEN`. That distinction is load-
    # bearing: a general-purpose token in a shared dotfile would otherwise be
    # picked up here and silently replace the CLI's working subscription login,
    # which is exactly how the first live teacher call failed.
    teacher_oauth_token: SecretStr | None = None
    logfire_token: SecretStr | None = None

    # ---- The SFT student (s28) --------------------------------------------
    # vLLM's OpenAI-compatible server on Modal (`sft/cloud/modal_app.py`),
    # behind Modal's proxy auth: STUDENT_URL is the deployed server's URL, and
    # the two tokens are the ones tau-telecom-sft already keeps in ~/.env.
    student_url: str | None = None
    modal_proxy_token_id: SecretStr | None = None
    modal_proxy_token_secret: SecretStr | None = None

    # ---- A local model ----------------------------------------------------
    # A local Qwen4 behind an OpenAI-compatible endpoint (Ollama itself is
    # :11434); `--open-model local-qwen4` calls it here. Bound to 127.0.0.1, no key.
    local_llm_url: str = "http://127.0.0.1:11435"

    # ---- Agent SDK runtime (the qa_agent experiment) ----------------------
    # The single-session challenger: one Claude session does triage, planning,
    # retrieval and calculation for a whole conversation, with the calculator
    # functions as its only tools. Env names follow the field names: SDK_MODEL,
    # SDK_BILLING, SDK_MAX_TURNS, SDK_TOTAL_TOKENS_LIMIT.
    # Both default to None, meaning "whatever the champion record says"
    # (`registry.champion_agent()`): the champion is an agent — prompt, model
    # and effort — and serving and eval passes run it as recorded. Setting
    # SDK_MODEL / SDK_EFFORT overrides it for one process; `run --sdk-model`
    # / `--sdk-effort` override it for one pass.
    sdk_model: str | None = None
    sdk_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # "api" bills ANTHROPIC_API_KEY per token — measurable per question, which
    # is what an eval needs. "subscription" reuses the CLI's login the way the
    # teacher does; the child environment for each is built in `llm.py` only.
    # Subscription only (owner's instruction, 2026-09-05). `llm.sdk_child_env`
    # refuses the api path outright unless SDK_ALLOW_API_BILLING=1; this default
    # means nothing has to remember to pass the flag.
    sdk_billing: Literal["api", "subscription"] = "subscription"
    # Agentic turns per *question* (tool calls count), not per conversation.
    sdk_max_turns: int = 8
    # Tokens per *conversation*, summed over every question's usage. Past it
    # the remaining turns are recorded as errors rather than attempted.
    sdk_total_tokens_limit: int = 60_000

    # ---- Teacher and judge models (s12) -----------------------------------
    # None → `llm.LM_TEACHER_MODEL` / `llm.LM_JUDGE_MODEL`. TEACHER_MODEL pins
    # the diagnose/distil teacher (the judge loop runs it on claude-sonnet-5);
    # JUDGE_MODEL pins the confidence judge (claude-haiku-4-5-20251001).
    teacher_model: str | None = None
    judge_model: str | None = None

    # ---- Serving runtime (s12) --------------------------------------------
    # Which runtime answers a live chat turn: the four-agent pipeline built
    # from `champion`, or one Agent SDK session per conversation built from
    # `sdk_champion`. The runtime decision (s11) moved to agent_sdk; the
    # pipeline stays selectable for comparison and for the tests that drive it
    # with stub models. Demo mode replays the recorded pack either way.
    serving_runtime: Literal["pipeline", "agent_sdk"] = "agent_sdk"
    # Whether a served agent_sdk turn is passed through the confidence judge
    # (`judge_champion`) before its answer is released. Off → every answer is
    # released, as before the judge existed.
    judge_enabled: bool = True
    # What a `low` band does. `advisory` shows the answer with the judge's
    # caution beside it; `gate` withholds it.
    #
    # The default is `advisory` because that is what the measurement supports
    # (s13). On the sealed test split the high band is 91.46% accurate against
    # 90.54% for releasing everything — +0.92pp, an interval that contains the
    # baseline — while gating withholds 33 answers to remove 6 wrong ones, 27
    # of the 33 being answers the runtime had got right. A guard-rail that
    # destroys four correct answers for every wrong one it stops is not worth
    # its cost as a gate; as a visible caveat the same signal is free. `gate`
    # is kept, and tested, for a judge that earns it — the promotion rule
    # (`gate_judges`) is what would settle that.
    judge_mode: Literal["advisory", "gate"] = "advisory"

    # ---- Prompts ----------------------------------------------------------
    # None → auto-detect highest version in prompts/. Otherwise pin (e.g. "v2").
    prompts_version: str | None = None
    # DSPy runner JSON overlay path; takes precedence over prompts_version.
    prompts_overlay_path: Path | None = None

    # ---- Evaluation -------------------------------------------------------
    # When True (default), skip already-scored conversations and merge cached + new.
    reuse_cache: bool = True
    # Async concurrency for api_eval.py and pydantic_agent.py.
    max_concurrency: int = 8

    # ---- DSPy / GEPA ------------------------------------------------------
    # Selects an input/output optimization run dir under runs/<gepa_name>/.
    # `None` means "unset" — consumers apply their own default:
    #   pydantic_agent.py defaults to DEFAULT_GEPA_NAME (the v2 run).
    #   dspy_agent.py interprets unset as "do a fresh optimization run".
    gepa_name: str | None = None
    # "smoke" (~30 min) or "real" (5–9 hr).
    gepa_mode: str = "smoke"
    # Set False to skip GEPA and only run baseline evaluation.
    run_gepa: bool = True
    # Resume target — path or "latest".
    resume_gepa: str | None = None
    # Output suffix label for dspy_predictions_<version>.csv after a GEPA run.
    version: str = "v_pending"
    # Repo-local DSPy LM cache directory.
    dspy_cachedir: Path = Field(default_factory=lambda: Path(".dspy_cache").resolve())

    # ---- Diagnosis harness (s7) -------------------------------------------
    # DeepSeek flagship model for the s7 diagnostic router + 4 specialist Fix
    # agents. Default = `deepseek-v4-pro` (1.6T/49B MoE) for highest-quality
    # reasoning during prompt optimisation. Override via `LM_MAX_MODEL=...`
    # to swap to `deepseek-v4-flash` (cheaper) or any DeepSeek model id.
    # Migrated from the legacy `deepseek-reasoner` alias which deprecates
    # 2026-07-24; the dspy/GEPA backend uses the same v4-pro identifier.
    lm_max_model: str = "deepseek-v4-pro"
    rules_dir: Path = Field(default_factory=lambda: DIAGNOSTICS_DIR)
    retry_n: int = 1
    max_prior_attempts_in_payload: int = 50
    # Output variant for the s7 harness. Controls the suffix used in every
    # artifact name (rules_<agent>_<variant>.jsonl, case_results_<variant>.jsonl,
    # diagnostic_results_<variant>.{csv,html}, etc.) AND the name of the
    # generated prompts module (src/convfinqa/prompts/<variant>.py). Operators
    # iterate by passing --variant v3_1, v3_2, ... or VARIANT=v3_1.
    # The corresponding base prompts version (input) is controlled separately
    # by --version / PROMPTS_VERSION — e.g. to chain v3_2 on top of v3_1:
    #   uv run python scripts/diagnose_failures.py --version v3_1 --variant v3_2
    variant: str = "v3_1"

    # ---- FastAPI / frontend ----------------------------------------------
    # Comma-separated CORS allow-list. Both localhost and 127.0.0.1 are needed
    # for the various ways the frontend dev server / preview can be reached.
    # In the container the SPA is same-origin, so this list only matters in dev.
    frontend_origins: str = (
        "http://localhost:5173,http://localhost:4173,"
        "http://127.0.0.1:5173,http://127.0.0.1:4173,http://127.0.0.1:8765"
    )

    # ---- Demo mode --------------------------------------------------------
    # The single flag that separates the public deployment from dev. When set,
    # every LLM call is refused at one choke point (`convfinqa.llm`) and chat
    # is served from the recorded demo pack instead. Read-only surfaces —
    # reports, splits, answers, traces, experiments — stay genuinely live.
    demo_mode: bool = False
    # Owner token for admin writes (promotion, research launches). Unset means
    # admin writes are refused outright rather than left open.
    owner_token: SecretStr | None = None

    # ---- Serving limits ---------------------------------------------------
    # Cheapest check first: a global in-flight cap, then a per-IP window.
    # In-memory is *correct* here — App Runner runs this at max-size 1.
    # App Runner terminates TLS and always sets X-Forwarded-For itself, so the
    # header can be trusted by default. Only the global in-flight cap (which
    # is not keyed by client) protects against a deployment where that
    # assumption doesn't hold; if trusted_proxy is ever set False, per-client
    # rate limiting falls back to request.client.host.
    trusted_proxy: bool = True
    max_inflight_turns: int = 4
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60
    # Hard ceiling on a single LLM call, and how many times to retry it.
    llm_timeout_seconds: float = 120.0
    llm_max_attempts: int = 4

    # ---- Tracking ---------------------------------------------------------
    # The central platform server (nmp-central-ai) by default; the env var
    # MLFLOW_TRACKING_URI overrides it. The demo image never contacts it — it
    # reads the committed snapshot instead. A `sqlite:`/`file:` value still
    # works for reading the archived local store, but nothing new logs there.
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "convfinqa"
    registered_model_name: str = "convfinqa-pipeline"
    # Persist per-stage IO for every serving turn. Off in tests.
    trace_capture_enabled: bool = True
    # Seed an *empty* trace store from the committed
    # `evaluation/traces_snapshot.jsonl.gz`, so a fresh checkout — and the demo
    # container, which is one — browses the recorded runs rather than only the
    # turns it has answered since it booted. A store with history of its own is
    # never touched. Off in tests, where seeding 8k rows into every temp store
    # would cost more than the tests do.
    trace_seed_from_snapshot: bool = True

    def require_deepseek_api_key(self) -> str:
        """Return the DeepSeek key, raising a clear error when it is absent.

        Called at LLM-construction time, never at import time — that ordering is
        what keeps a keyless clone (and the demo image) fully importable.
        """
        if self.deepseek_api_key is None:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. It is required for any call that "
                "reaches the model. Set it in ~/.env or the process environment; "
                "read-only routes, the test suite, and DEMO_MODE=1 need no key."
            )
        return self.deepseek_api_key.get_secret_value()


settings = Settings()  # singleton import-time instance
