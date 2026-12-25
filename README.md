# ConvFinQA Agent

A production gen-AI system for [ConvFinQA](https://github.com/czyssrs/ConvFinQA): multi-turn financial QA over report text and tables. A four-stage agent pipeline, plus the surfaces that make it operable — per-turn tracing, experiment tracking, a champion/challenger registry with an enforced promotion contract, an automated prompt-research loop, and a keyless public demo.

Two deployments, one build:

| | dev | demo (public) |
|---|---|---|
| Chat | live against the champion bundle | replayed from recorded conversations |
| Splits, answers, traces, experiments, production metrics | live | live — same committed artifacts |
| Promote / launch research (admin console) | owner-token gated | visible, **read-only** — route filter + disabled controls + server 501/403 |
| API keys present | yes | **none, by construction** |

`DEMO_MODE` is baked into the image, so no infrastructure change can turn the public URL into a billable one.

## Evaluation Results

**Current champion: `sdk_v1`, 90.5% accuracy** (316 of 349 questions on the gate split, which the eval loop does not train on), up from 77.1% for `v2` on the same questions.

| version | what changed | gate split (349 q) |
|---------|--------------|-------------------:|
| `v2` | four-agent pipeline, prompts optimised with GEPA | 77.1% |
| `v8` | retriever prompt rewritten by the eval loop | 81.7% |
| **`sdk_v1`** | the `v8` prompts distilled into one Claude session | **90.5%** ← champion |

Each step was promoted on a paired significance test (p = 0.040, then p = 0.0003). Two caveats apply to the last one: the model and the architecture changed together, and the questions come from a public dataset. See [the Agent SDK experiment](#the-agent-sdk-experiment-s10) and the [case study](https://nmp-dsci.github.io/projects/convfinqa-agent/).

### Earlier results: the four-agent pipeline on 770 questions

Cached Pydantic AI evaluator across prompt versions. Reproduces offline from committed `evaluation/predictions/pydantic_predictions_<version>.csv` — no API calls when `REUSE_CACHE=1`.

### A note on what "held out" means here

The scored set is all 200 sampled conversations (770 questions), and **GEPA trained on 120 of them**. So the 770-question figure mixes conversations the optimizer saw with ones it did not, and is reported as *overall*, never as held out. The genuinely never-seen subset is 80 conversations / **309 questions**:

| version | never-seen (309 q) | overall (770 q) |
|---------|-------------------:|----------------:|
| v1      | 72.8%              | 73.0%           |
| **v2**  | **77.7%** ← champion at the time | 77.1% |
| v3_1    | 73.5%              | 76.2%           |

The v1 → v2 improvement is slightly *larger* on never-seen data (+4.9 pp) than the overall figure suggests (+4.2 pp); v3_1's regression is correspondingly larger. Both numbers are surfaced in the app, and split membership is inspectable under **Evaluations** (`/admin/evaluations`) — `GET /eval/splits`.

Note also that two 60/40 "train" splits exist in the codebase with the same seed but different shuffles (`data.loader.train_report_ids` uses a pandas `.sample()`; `data.loader.optimizer_split()` reproduces the DSPy backend's `random.Random(42).shuffle()`). They agree on only 78 of 120 conversations. **GEPA ran against `optimizer_split()`**, so that is the one every held-out claim is measured against.

```bash
REUSE_CACHE=1 uv run convfinqa-eval
```

```
[v1] cache hit: 200/200 conversations (770 questions) — skipping
[v1] combined accuracy: 73.0%  (562/770 questions)
Wrote evaluation/predictions/pydantic_predictions_v1.html

[v2] cache hit: 200/200 conversations (770 questions) — skipping
[v2] combined accuracy: 77.1%  (594/770 questions)
Wrote evaluation/predictions/pydantic_predictions_v2.html

[v3_1] cache hit: 200/200 conversations (770 questions) — skipping
[v3_1] combined accuracy: 76.2%  (587/770 questions)
Wrote evaluation/predictions/pydantic_predictions_v3_1.html

------------------------------------------------------------------------
Cut                      Count            v1            v2          v3_1
------------------------------------------------------------------------
Overall                    770        73.0%         77.1%         76.2%

turn_type=Number           284        85.2%         87.7%         89.8%
turn_type=Program          486        65.8%         71.0%         68.3%

conv_type=Type I           640        75.2%         78.8%         78.8%
conv_type=Type II          130        62.3%         69.2%         63.8%

question=0                 200        81.0%         82.0%         79.0%
question=1                 199        75.4%         79.4%         82.4%
question=2                 160        70.0%         75.6%         73.1%
question=3                 116        68.1%         69.8%         71.6%
question=4                  60        61.7%         75.0%         71.7%
question=5                  24        62.5%         66.7%         58.3%
question=6                  10        70.0%         90.0%         80.0%
question=7                   1         0.0%          0.0%          0.0%
------------------------------------------------------------------------
```

**v2 is the current best prompt version.** It beats v1 by +4.1 pp overall; biggest gains are on program turns (+5.2 pp), Type II conversations (+6.9 pp), and deeper turns (`question=4`: +13.3 pp, `question=6`: +20.0 pp).

**v3_1 (the first s7 harness output) regressed by −0.9 pp against the v2 baseline it was optimising** — 76.2% vs 77.1%. The regression is not uniform, and the split is the useful signal:

| Cut | v2 → v3_1 | Read |
|---|---:|---|
| `turn_type=Number` | **+2.1 pp** (87.7 → 89.8) | Retrieval-shaped rules landed. |
| `turn_type=Program` | **−2.7 pp** (71.0 → 68.3) | Program-construction rules hurt more than they helped. |
| `conv_type=Type II` | **−5.4 pp** (69.2 → 63.8) | Worst cut; hybrid multi-hop chains are the most brittle under added rules. |
| `conv_type=Type I` | 0.0 pp (78.8 → 78.8) | Flat. |

The likely cause is the shape of the rule store: 24 of the 39 promoted rules target the `preprocess` agent, so v3_1 loads the program-decomposition prompt with case-specific rules that generalise poorly to unseen conversations. Rules verify against the single case that produced them (turns `0..k`), which does not gate against collateral damage elsewhere in the sample.

This result is what motivated [`ai_specs/s8-optimisation-testing.md`](ai_specs/s8-optimisation-testing.md) — a bench comparing three alternative optimisation techniques (TextGrad, ProTeGi, PromptWizard) against the s7 baseline. **s8 is specified but not implemented.**

### Version differences

- **v1** — Original baseline. Compact instructions per agent: classify (triage), decompose (preprocess), look up (retriever), compute (calculator). Same four-stage pipeline as v2; differences are purely in the system prompts. See `src/convfinqa/prompts/v1.py`.
- **v2** — GEPA-optimised prompts produced by a full real run (`gepa_real_20260502_005251`). Prompts are longer and more explicit: worked examples, explicit percentage convention (`multiply(..., 100)` outermost), clearer Type I vs Type II conversation guidance, and tighter sub-question specification rules (year + entity + metric). Pipeline structure and tools are unchanged from v1. See `src/convfinqa/prompts/v2.py`.
- **v3_1, v3_2, v3_N** *(generated)* — Each is a variant produced by the s7 prompt-improvement harness. `v3_1` assembles from `v2` baseline + `rules_<agent>_v3_1.jsonl`; `v3_2` assembles from `v3_1` baseline + `rules_<agent>_v3_2.jsonl`; and so on. Pass `--variant <name>` to the harness to start a new variant; chain via `--prompts-version <prev> --variant <next>`. Never hand-edited. See §Prompt-Improvement Harness (s7) below.
  - **`v3_1`** — Built from `v2` + 39 verified rules (`preprocess` 24, `retriever` 7, `calculator` 5, `triage` 3) over the 95 first-wrong-per-conversation cases. Scored 76.2%, a −0.9 pp regression vs v2. **Not promoted.**
  - **`v3_2`** — *Abandoned, archived.* Round 2 ran diagnose/propose over 94 cases but promoted no rules — the `rules_*_v3_2.jsonl` stores were empty and `prompts/v3_2.py` was never assembled, so there is no v3_2 to evaluate. Its artifacts now live under `archive/evaluation/diagnostics/` (see `archive/README.md`). Starting a new round means re-running the full loop with `--prompts-version v3_1 --variant v3_2` and letting Step 3 (verify) execute.

### Known state of the s7 case caches

`case_results_<variant>.jsonl` is **overwritten** by each run rather than merged (`--force` is a documented no-op). Both committed `case_results` files were last written by a diagnose/propose pass, so every record carries `verify_result: null` and `resolved: false` — that reflects the last pass, not the full v3_1 run. The verification metadata that actually matters survives in the rules store: every rule in `rules_<agent>_v3_1.jsonl` carries `verified_at` and the `verified_on` case it was verified against.

## Production surfaces

The frontend is the portfolio's house UI — the same app as DataAgentBench's and tau2-loop's,
in blue: a sticky header with eight tabs in one story order, IBM Plex serif/sans/mono, plain
CSS on shared tokens, following the OS theme. The kit lives in `nmp-central-ai/ui/` and is
vendored in `frontend/src/kit/`; the brief is `DESIGN.md`.

| Tab · route | What it answers |
|---|---|
| **Overview** · `/` | The result with its baseline and caveat: the runtime progression, the readiness strip, recorded conversations to jump into. |
| **Filings & questions** · `/filings` | What the benchmark is: every split's questions beside gold answer and gold program. |
| **Scoring** · `/scoring` | How a turn is judged: execution accuracy, gold-derived attribution, the one-sided cluster McNemar gate, and the confidence judge that was tried and not adopted. |
| **Leaderboard** · `/leaderboard` | The paper's FinQANet, GPT-3 and human-expert rows beside our two runtimes, on one axis, with the caveats. |
| **Runs** · `/runs`, `/runs/legacy`, `/runs/traces`, `/runs/traces/:id` | Every test pass of every agent (train behind `?train=1`), the older per-version slice table, and every served turn stage by stage. |
| **Optimise** · `/optimise`, `/optimise/campaigns`, `/optimise/runtimes`, `/optimise/fine-tuning`, `/optimise/research` | The Story: test accuracy over time for champion and challengers; campaigns and the append-only promotion history; how we got to `sdk_v1`; the SFT student's fine-tuning rounds (base → sft1 → sft2, then DPO v1 scored on val only, test still sealed); the retired s7 rule research. |
| **Agent** · `/agent`, `/agent/readiness`, `/agent/chat/*` | The pipeline, the one place a model is built, the bundle fingerprint, deploy and open work; the R1–R9 scorecard; and the chat itself. |
| **Gold review** · `/gold` | Gold labels the loop flagged as suspect or could not settle, and how each was adjudicated. |

The Console's old addresses (`/chat/*`, `/admin/*`, `/debrief`) redirect to their tab.

Every page is visible **read-only** in the public demo — that is
intentional exposure, not a leak. The demo gate is three layers: a route
filter, a real `<fieldset disabled>` around every write control, and a server
501/403 on the write itself, so viewing is always allowed and acting never is.

Observability is scoped to turns only: the per-turn trace store (`Traces`)
plus `GET /metrics/production` (turn counts, latency/cost/accuracy, hourly
series, split by `serving` / `demo` / `eval` source). Per-call span capture and
service-level counters are deliberately not built — Logfire/OTel spans are
constructed and dropped in-process; setting `LOGFIRE_TOKEN` in dev is the
recovery path, not a code change. Latency and cost tiles that have no metered
data render an em dash with a reason rather than a flattering zero.

## Tracking, versioning and promotion

A "model version" here is a **bundle**, not a checkpoint — prompts + GEPA
overlay + both model ids + dataset hash + code SHA, versioned together and
stamped on every run, CSV and serving session (`convfinqa.tracking.bundle`).

The promotion contract, enforced in `tracking/registry.py` and
`tracking/comparator.py`:

1. **Every bundle is registered** — hand-edited prompts, an s7 round, a GEPA run,
   no difference. Specs are never deleted, so failed challengers keep their
   evidence as long as champions do.
2. **It is evaluated** on the never-seen split.
3. **The comparator decides.** First version is champion by default; after that,
   promotion needs a **net-positive paired comparison** — strictly more
   questions fixed than broken on the shared question set. Individual
   pass→fail flips no longer veto promotion on their own (rule changed
   2026-09-02, at the owner's direction); each flip is still listed on the
   verdict, together with the exact McNemar p over the discordant pairs, and
   flagged when the sample can't support significance at α=0.05 — so a
   small-sample promotion is recorded as what it is, not hidden behind a
   pass/fail badge.
4. **Promotion is append-only** — an alias move recorded with timestamp,
   comparator verdict and the runs behind it.

See §Eval loop (M1) & teacher (M2/M2.5) below for the targeted, single-subagent
variant of this contract that the evalloop CLI drives.

```bash
uv run convfinqa-mlflow status                    # config, aliases, versions
uv run convfinqa-mlflow compare v2 v3_1           # exit 1 if not promotable
uv run convfinqa-mlflow promote v3_1              # refused unless it passes
uv run convfinqa-mlflow backfill                  # rebuild history from git
uv run convfinqa-mlflow snapshot                  # export for the demo image
uv run convfinqa-mlflow traces-snapshot           # export the trace store the demo image seeds from
make -C ../nmp-central-ai up                     # central MLflow server; UI at http://localhost:5000
```

Tracking goes to the portfolio's central MLflow server (`../nmp-central-ai`,
`http://localhost:5000`, Postgres-backed, server-proxied artifacts). It is the
default; `MLFLOW_TRACKING_URI` overrides it, and the evalloop runner refuses to
start when the server does not answer `/health`. The pre-2026-09-21 local stores (`mlruns/mlflow.db`, `.mlflow/`) are archived read-only, not migrated; set `MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db` to read old runs, never to log new ones.

Logging lives *inside* the eval/GEPA/s7 runners rather than beside them, so a
run cannot happen without being recorded — an experiment history with silent
gaps is worse than none.

## Eval loop (M1) & teacher (M2/M2.5)

`convfinqa-evalloop` (`src/convfinqa/evalloop/`) is a second, self-improving
promotion path alongside the s7 harness and GEPA, built to run against the
committed splits (`convfinqa-evalloop make-splits` → `evaluation/splits/eval_loop_v1.json`,
train/test/holdout) rather than the full 770-question corpus:

- **M1 — net-positive gate.** `run --split train --version <v> --n-reports N`
  scores a version over N reports with full MLflow tracing (`--n-questions N`
  truncates by cumulative question count instead — walking the split in
  manifest order until the budget is met — as a per-run subsample rather than
  a resize of the committed manifest; mutually exclusive with `--n-reports`);
  `gate --promote` applies the net-positive paired comparison above and
  refuses `--promote` on train-split evidence — promotion evidence must come
  from the unseen test split.
- **M2 — teacher diagnosis.** `diagnose` runs a teacher LLM over each report's
  first-wrong question against gold answer/program and attributes it to one of
  `triage` / `preprocess` / `retriever` / `calculator` (taxonomy frozen in
  `evalloop/teacher.py::TEACHER_PROMPT`); `propose` turns those diagnoses into a
  challenger that changes exactly **one** subagent's prompt; `gate-targeted
  --target-agent <agent> --promote` promotes it when that agent's first-fault
  count drops and overall paired accuracy does not regress, on test-split
  evidence, recorded via `registry.promote(force=True, reason=...)`.
- **M2.5 — per-agent prompt lineage.** Each of the four subagents has its own
  versioned lineage in `registry.json → agent_prompts` (content hash is truth,
  a `t3.p4.r3.c3`-style sequence number is the human handle); a bundle is a
  lockfile of the four components. `backfill-prompts` seeds the lineage from
  the committed prompt modules and `mirror-prompts` mirrors each agent into
  MLflow's Prompts tab. Every eval run also logs a per-agent, gold-derived
  metric panel with zero extra API calls (`acc_triage_turn_type`,
  `acc_preprocess_plan`, `retriever_operand_recall`, `acc_calculator_exec`,
  `calculator_acc_given_full_recall` — `evalloop/stage_scores.py`), and
  `gate-targeted` judges the target agent on its own metric, falling back to
  attribution counts when there isn't one.
- **M3 — sealed release gate.** `release --i-know-this-opens-the-holdout` opens
  the once-per-release holdout for the current champion only; every opening is
  recorded in registry history so a later version can't reuse it as unseen
  evidence, and a `released` alias moves on pass.

```bash
uv run convfinqa-evalloop make-splits
uv run convfinqa-evalloop run --split train --version v4 --n-reports 10
uv run convfinqa-evalloop run --split train --version v4 --n-questions 50
uv run convfinqa-evalloop gate --baseline-csv A.csv --candidate-csv B.csv \
  --baseline-version v3_1 --candidate-version v4 --promote

uv run convfinqa-evalloop diagnose --csv <run.csv> --version v3_1
uv run convfinqa-evalloop propose  --diagnoses <diagnoses.jsonl> --base-version v3_1 --new-version v4
uv run convfinqa-evalloop gate-targeted --target-agent retriever \
  --baseline-csv A.csv --candidate-csv B.csv --baseline-version v3_1 --candidate-version v4 --promote

uv run convfinqa-evalloop backfill-prompts
uv run convfinqa-evalloop mirror-prompts --version v4

# Teacher trust check: label ~30 cases, score agreement against the teacher (bar: kappa >= 0.7)
uv run convfinqa-evalloop kappa --make --diagnoses evaluation/diagnostics/evalloop/diagnoses_*.jsonl
uv run convfinqa-evalloop kappa --labels <filled_sheet.csv>

uv run convfinqa-evalloop release --i-know-this-opens-the-holdout
```

MLflow tracing (`tracking/tracing.py`) is always on for evalloop runs — every
LLM call lands as a span (run → report → question → named agent stage →
`Agent.run`), linked to the MLflow run via `mlflow.pydantic_ai.autolog()`;
serving opts in with `MLFLOW_TRACING=1`. The two tracer providers (MLflow and
Logfire) stay separate — never set `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false`
to merge them, it crashes Pydantic AI runs.

Validated first on a 10-report smoke (a retriever-only challenger, `v4`, was
correctly refused — test-split evidence showed calculator accuracy collapse
even though train accuracy and retriever recall both improved, which is the
per-agent panel doing its job), then for real on 50 reports: the teacher found
30 first-faults (14 preprocess / 10 retriever / 3 calculator / 3 triage, plus 4
`gold_suspect` rows), a preprocess-only challenger `v5` was proposed, and it
promoted on the sealed-from-optimisation test split (77.5% → 79.7%, +2.14pp,
12 fixed vs. 8 broken, McNemar p=0.503) — the first fully-protocol promotion.
Later campaigns (below) moved the pipeline's best again; **`v8` is the pipeline
champion** (`evaluation/registry.json → aliases.pipeline_champion`). The
overall champion is now an agent configuration — see the Agent SDK section.

The **Dataset page** (`/admin/dataset`, backed by `GET /eval/dataset?split=`)
lists every split's `report_id` / question / gold answer / gold program /
`turn_type` side by side, so a human can settle the `gold_suspect` rows the
teacher flags.

### Campaigns

A **campaign** is the unit of optimisation work: up to five experiments
against one fixed gate split, reviewed as a whole, with a target agent
rotating off after two consecutive rejections (`evalloop/campaign.py`). Each
experiment runs the M2/M2.5 loop above end to end — train draw, diagnose,
propose, targeted gate, promote-or-reject — for exactly one subagent's prompt.

```bash
EVAL_MANIFEST=eval_loop_v2 uv run convfinqa-evalloop cycle --campaign c01
uv run convfinqa-evalloop campaign-status --campaign c01   # used / promoted / blocked
uv run convfinqa-evalloop story                            # evaluation/story.json + docs/optimization/index.html
```

The **Experiments page** (`/optimise/campaigns`, backed by `GET /eval/campaigns`)
and the published `docs/optimization/index.html` write-up both read
`evaluation/story.json`, so rebuild both with `story` after a cycle.
Promotion requires net-positive **and** one-sided cluster-corrected McNemar
p < 0.05 (`tracking/comparator.py::promotable_significant`) — campaign `c01`
promoted `v8` at p=0.040; `c02` and `c03` each ran two experiments that were
both rejected, so the champion held at `v8`.

### The Agent SDK experiment (s10)

A second runtime, `--runtime agent_sdk`, answers each conversation with **one
Claude Agent SDK session** holding the six calculator functions as its only
tools and one system prompt (`prompts/sdk_vN.py`, distilled from the pipeline
champion's four). It runs through the same loop — train draw, a diagnosis
agent that files each first-wrong case under a failure class, a teacher that
edits the one prompt in tagged areas, the same one-sided cluster-corrected
McNemar gate on the same fixed split — and promotes the one `champion`
alias (an agent: prompt + runtime + model + effort, recorded in
`registry.json → champion_agent`); the pipeline keeps its best as
`pipeline_champion`. Every diagnosis, edit and verdict from
both arms lands in three append-only ledgers under
`evaluation/diagnostics/evalloop/`, joined by id.

```bash
uv run convfinqa-evalloop sdk-distil --source-version v8 --new-version sdk_v1
uv run convfinqa-evalloop cycle --campaign s01 --runtime agent_sdk
uv run convfinqa-evalloop ledger-trace --question-id <report>_q<n>   # case -> edits -> verdicts
uv run convfinqa-evalloop story   # also renders docs/optimization/agent-sdk.html
```

The write-up lives at [`docs/optimization/agent-sdk.html`](docs/optimization/agent-sdk.html),
beside the campaign page and built from the same `story.json`: the two runtimes
side by side on the gate split, the verdict between them, and every SDK
experiment including the rejected ones. `sdk_v1` was gated against pipeline
champion `v8` on 349 paired questions and became the universal champion
(`claude-sonnet-5`, effort `high`): 90.54%
vs 81.66% (+8.88pp, p=0.0003), the gain concentrated on program turns
(+13.03pp) with number turns unchanged. The page documents two caveats
alongside that figure — a public-dataset contamination risk and a
model/architecture confound — rather than hiding them.

`run --sdk-model <id>` scores the same `sdk_vN` prompt on a different model as a
plain scoring pass — no optimisation, no promotion — and `story.sdk_model_comparison`
pairs it against the reference model on the write-up's model-swap table. Swapping
claude-sonnet-5 for claude-haiku-4-5-20251001 measured the model's share of the
confound above: 87.39% vs 90.54% (−3.15pp), still +5.73pp over the optimised
pipeline — the architecture half stays open, since running the four-agent pipeline
on a Claude model needs an API endpoint this project deliberately does not use.

The champion's model is swapped only on a `story.model_swap_verdict` of `beats`
or `matches` (test 95% CI lower bound ≥ −3pp, train a veto), via
`registry.promote_agent`, with the challenger paired against sdk_v1's committed
runs, never a re-run. Claude Haiku 5.5 at effort `high` measured 87.39% vs
90.54% (−3.15pp) and `falls_short`, so the champion stayed on Sonnet 5.

## Demo mode

```bash
DEMO_MODE=1 uv run python -m uvicorn convfinqa.serving.app:create_app \
  --factory --workers 1 --port 8765          # works with no API key at all
uv run convfinqa-demo-pack --n 8             # rebuild the recorded pack
```

The pack is reconstructed from committed prediction CSVs — every row already
carries the full per-stage IO — so recording it costs **zero API calls**.
Replay emits the same SSE events as the live path, paced so a real 30–60 s turn
plays in about four seconds. Below the fuzzy-match threshold it declines rather
than serving the nearest recording: confidently returning another filing's
number would be the worst failure a system about numerical accuracy could have.

## Container & deploy

```bash
docker compose up demo     # exactly what ships: no keys, replayed chat
docker compose up dev      # same image, live model, your key
make -C ../nmp-central-ai up  # the tracking server (registry, experiments, traces) is the central platform
./scripts/demo_smoke.sh http://localhost:8080
```

One container serves the API and the built SPA from the same origin. Push to
`main` → CI must pass → `deploy-aws.yml` assumes an AWS role via GitHub OIDC
(no stored keys), builds and pushes to ECR, App Runner auto-deploys `:latest`,
Terraform reconciles, and the smoke test asserts `mode=demo`, a registered
champion, the committed evidence, and a 403 on an admin write.

Infrastructure is ECR + App Runner + a 5xx alarm — no VPC, no database, no
Secrets Manager. Measured 225 MiB RSS at rest, 315 MiB with every prediction CSV
cached, so the 1 GB instance is the honest floor. Roughly $5–15/month; demo mode
is the real cost control, since the public deployment performs no inference.


## Current Layout

The repository uses a `src/convfinqa/` package layout. No Python modules remain at the repo root — everything imports through `convfinqa.*`.

| Path | Purpose |
|---|---|
| `src/convfinqa/config.py` | Settings and dotenv loading. |
| `src/convfinqa/data/loader.py` | Dataset loader, canonical `qa_data`, `_DOCS`, evaluation sample. |
| `src/convfinqa/data/schemas.py` | Shared Pydantic models. |
| `src/convfinqa/pipeline/` | Shared stage models, calculator tools, wire format, runner import path. |
| `src/convfinqa/backends/` | Backend import paths for DSPy and Pydantic AI. |
| `src/convfinqa/evaluation/` | Metrics, cache, evaluation runners, reporting, API evaluation import paths. |
| `src/convfinqa/prompts/` | Versioned prompt modules (`v1`, `v2`, generated `v3_1`, `v3_2`, …). |
| `src/convfinqa/diagnosis/` | s7 diagnose → route+fix → verify harness (per-case prompt improvement). CLI implementation lives in `diagnosis/cli.py`. |
| `src/convfinqa/llm.py` | **The single LLM choke point.** Every model is built here; retry/timeout policy and the demo gate live here and nowhere else. |
| `src/convfinqa/tracking/` | Bundle fingerprint, trace store, MLflow logging + tracing (`tracing.py`), comparator, registry, per-agent prompt lineage (`prompt_ledger.py`), backfill, snapshot, CI gate. |
| `src/convfinqa/evalloop/` | Self-improving eval loop (M1/M2/M2.5): splits, runner, teacher diagnosis, targeted-challenger proposal, net-positive and significance-gated targeted gates, kappa tooling, sealed M3 release, and campaigns (`campaign.py`, `cycle.py`) that bundle a train-diagnose-propose-gate cycle into one call. `convfinqa-evalloop` CLI. See §Eval loop (M1) & teacher (M2/M2.5) and §Campaigns. |
| `src/convfinqa/serving/` | FastAPI app, routers (`chat`, `evaluation` incl. `/eval/dataset`, `traces`, `admin`, `metrics`), session store, limits, research runner. |
| `src/convfinqa/error_codes.py` | Closed `ErrorCode` vocabulary a failed turn is classified into, alongside its free-text message. |
| `src/convfinqa/serving/demo_pack/` | Recorded conversations + replay, so the keyless demo streams like the live app. |
| `src/convfinqa/optimization/` | GEPA and prompt optimisation entry points. |
| `scripts/` | Installed command entry points. `diagnose_failures.py` is a thin shim over `convfinqa.diagnosis.cli:main`. |
| `ai_specs/` | Design specs — `s7-prompt-optimisation.md` (implemented), `s8-optimisation-testing.md` (specified, not implemented). |
| `frontend/` | React/Vite operator console — landing board, chat, admin section. See §Production surfaces. |
| `evaluation/predictions/` | Cached prediction CSVs + dark-themed HTML reports + joined CSVs. Tracked in git so accuracy reproduces offline. |
| `evaluation/diagnostics/` | s7 harness stores (`rules_*`, `rule_attempts_*`, `diagnostic_results_*`, …); `evalloop/` subdir holds teacher diagnoses and the kappa labelling sheet. Tracked in git. |
| `evaluation/splits/` | Committed eval-loop split manifest (`eval_loop_v1.json`: train/test/holdout `report_id`s). Tracked in git. |
| `runs/` | GEPA optimization artifacts (`optimized_runner.json`). Tracked in git so prior runs are usable on any clone. |
| `evaluation/registry.json`, `evaluation/mlflow_snapshot.json` | Bundle registry (including per-agent prompt lineages in `agent_prompts`) + exported experiment history. Tracked, and baked into the demo image. |
| `evaluation/story.json`, `evaluation/readiness.json` | The campaign record and the readiness scorecard. Tracked, and baked into the demo image — the whole Runtimes page, the campaign track, the progression chart, the judge panel and the readiness strip read one or the other. |
| `evaluation/traces_snapshot.jsonl.gz` | The trace store exported verbatim (8.4k turns, 6 MB gz). Tracked, and baked in: it seeds a store with no turns of its own, so the demo browses the recorded runs rather than only what it has replayed. |
| `archive/` | Retired experiment by-products (GEPA iteration logs, DSPy/API parity CSVs, the abandoned s7 `v3_2` round). Nothing reads it; `archive/README.md` lists what moved. |
| `infra/terraform/` | `bootstrap/` (run once: the OIDC deploy role) and `demo/` (ECR + App Runner + alarm). |
| `Dockerfile`, `docker-compose.yml` | The demo image and the local dev/demo toggle; `dev` joins the central platform's `nmp-central` network to reach MLflow. |
| `.dspy_cache/` | DSPy LM response cache (~366 MB). Gitignored; rsync between machines for warm scoring. |
| `mlruns/`, `.mlflow/`, `.traces/` | Archived pre-2026-09-21 MLflow stores (read-only, not migrated — tracking now goes to the central server) and the local trace DB. Gitignored — the committed snapshots are what ship (`convfinqa-mlflow snapshot`, `convfinqa-mlflow traces-snapshot`). |

## Pipeline

Every turn flows through the same four stages:

```text
question + report + history
  -> triage      -> turn_type, conv_type
  -> preprocess  -> sub_questions, program        (program turns only)
  -> retriever   -> raw values / direct answer
  -> calculator  -> final computed answer         (program turns only)
```

Calculator tools are `add`, `subtract`, `multiply`, `divide`, `exp`, and `greater`.

## Setup

```bash
uv sync
cd frontend && npm install
```

Required environment for model-backed runs:

```bash
DEEPSEEK_API_KEY=sk-...
```

Optional:

```bash
ANTHROPIC_API_KEY=...
LOGFIRE_TOKEN=...
```

## Evaluation

Run the cached Pydantic AI evaluator across prompt versions:

```bash
REUSE_CACHE=1 uv run convfinqa-eval
```

Expected cached baseline:

| Version | Accuracy |
|---|---:|
| `v1` | `73.0%` (`562/770`) |
| `v2` | `77.1%` (`594/770`) |
| `v3_1` | `76.2%` (`587/770`) |

The sweep auto-discovers every `prompts/v*.py` module via `prompts.latest_all()`, so a new variant appears in the comparison table with no registration step.

Useful variants:

```bash
PROMPTS_VERSION=v2 uv run convfinqa-eval
REUSE_CACHE=0 uv run convfinqa-eval
```

Outputs are written under `evaluation/predictions/`, for example:

- `pydantic_predictions_v2.csv`
- `pydantic_predictions_v2_joined.csv`
- `pydantic_predictions_v2.html`

## Serving

Start the backend:

```bash
uv run python -m uvicorn convfinqa.serving.app:create_app --factory --workers 1 --port 8765
```

`--workers 1` is required because session state is stored in memory.

Smoke check:

```bash
curl http://127.0.0.1:8765/healthz
curl http://127.0.0.1:8765/eval/runs
```

Expected `/eval/runs` (auto-discovered from `prompts/`, so it grows as variants are added):

```json
["v1", "v2", "v3_1"]
```

## CLI

Against a running backend:

```bash
uv run python -m convfinqa.serving.cli
uv run python -m convfinqa.serving.cli ask --report <id> --question "..."
uv run python -m convfinqa.serving.cli reports
```

Start the API via installed script:

```bash
uv run convfinqa-serve
```

## API Evaluation

Drive the running FastAPI server over the held-out evaluation sample:

```bash
uv run convfinqa-eval-api
PROMPTS_VERSION=v2 uv run convfinqa-eval-api
```

Outputs include `api_predictions_<version>.csv`, joined CSVs, and model comparison tables when matching DSPy/Pydantic CSVs exist.

## Prompt-Improvement Harness (s7)

Per-case **Step 1 — Diagnose → Step 2 — Propose → Step 3 — Verify** loop over first-wrong-per-conversation cases in `pydantic_predictions_v2.csv`. Promotes verified rules into `prompts/<variant>.py` (default `v3_1`).

Two independent version axes control input/output:
- **`--prompts-version <name>`** — *input* prompts the harness reads — the baseline being optimised. Default `settings.prompts_version` (from `PROMPTS_VERSION` env) or `v2`. Any existing module in `prompts/` is valid (`v1`, `v2`, `v3_1`, …). Same name as `convfinqa-eval`'s `PROMPTS_VERSION` so the version identifier is consistent end-to-end.
- **`--variant <name>`** — *output* variant name (default `v3_1`). Controls every artifact suffix (`rules_<agent>_<variant>.jsonl`, `case_results_<variant>.jsonl`, `diagnostic_results_<variant>.{csv,html}`, `unresolved_cases_<variant>.json`) AND the name of the generated prompts module (`prompts/<variant>.py`).

To iterate, pass a **new** `--variant` each round and chain its `--prompts-version` to the previous variant.

### Run modes

Three operator modes, each a strict subset of the next. All three steps are cached in `case_results_v3_1.jsonl` — a `--diagnose-only` pass primes Step 1, `--propose-fix` adds Step 2, a full run adds Step 3. Subsequent runs reuse cached steps for free; with all three caches hot, a re-run makes **zero LLM calls and zero verify replays**.

| Mode | Flag | Steps | First-run cost per non-ambiguous case | All-cache-hit cost | Writes rule store? | Regenerates `v3_1.py`? |
|---|---|---|---|---|---|---|
| Diagnose-only | `--diagnose-only` | Step 1 | 1 router LLM call | 0 | No | No |
| Propose-fix | `--propose-fix` | Step 1 + Step 2 | 1 router + 1 specialist LLM call | 0 | No | No |
| Full | *(default)* | Step 1 + Step 2 + Step 3 | router + specialist + `k+1` turn-replays | 0 (bookkeeping only, dedup'd) | Yes (on passing verify) | Yes (post-loop) |

`--diagnose-only` and `--propose-fix` are mutually exclusive. Disable specific step caches with `--no-diagnose-cache` / `--no-propose-cache` / `--no-verify-cache`.

The flags below show the explicit `--prompts-version v2 --variant v3_1` form. These are the defaults, so they can be omitted on first iteration — but stating them makes the optimisation direction obvious (`v2 → v3_1`) and matches what subsequent iterations need (`--prompts-version v3_1 --variant v3_2`).

```bash
# Step 1 only — cheap router classification, no propose, no verify
uv run python scripts/diagnose_failures.py \
  --prompts-version v3_1 --variant v3_2 \
  --diagnose-only --reset-rules

# Step 1 + Step 2 — also propose a fix per case, still skip verify.
# Reuses Step 1 diagnose cache if present, so this is "specialist LLM only".
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --propose-fix

# Full loop — Step 1 + Step 2 + Step 3, promotes verified rules into the store
# AND writes prompts/v3_1.py.
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --reset-rules --skip-regression
```

### Iterating with variants

Each variant is a self-contained universe of artifacts (rules JSONL, attempts JSONL, case_results, diagnostic_results, prompts module). Names must be Python-importable — use underscores, not dots (`v3_2`, not `v3.2`).

```bash
# Iteration 1: build v3_1 from v2 baseline (this is the default behaviour).
uv run python scripts/diagnose_failures.py --prompts-version v2 --variant v3_1

# Iteration 2: build v3_2 from v3_1 baseline.
# - Loads prompts/v3_1.py as the input.
# - Writes prompts/v3_2.py + evaluation/*_v3_2.* artifacts.
# - Step caches are per-variant — v3_2 starts fresh, v3_1's cache is untouched.
uv run python scripts/diagnose_failures.py --prompts-version v3_1 --variant v3_2

# Iteration 3 (and beyond):
uv run python scripts/diagnose_failures.py --prompts-version v3_2 --variant v3_3
```

- Each variant lives alongside the others — `v3_1` and `v3_2` artifacts never collide.
- `--reset-rules` only truncates the *current* variant's stores; other variants are untouched.
- `--stage assemble --variant <name>` re-assembles `prompts/<name>.py` from that variant's rules JSONL.
- Never use the same name for `--prompts-version` and `--variant` — it would double-apply the variant's rules onto its own baseline.

### Smoke runs

```bash
# Single case, single attempt, fresh stores (fastest end-to-end smoke)
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --limit 1 --reset-rules --skip-regression

# 10 cases with up to 2 retries (retry_n=3 ⇒ 3 total attempts max)
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --limit 10 --retry-n 3 --skip-regression
```

### Full corpus run

```bash
# All 95 first-wrong cases (omit --limit). Default retry_n=1.
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --reset-rules --skip-regression
```

### Typical workflow

All four commands target the same `(--prompts-version v2, --variant v3_1)` universe — step caches in `case_results_v3_1.jsonl` carry across the four calls, so each step pays its cost once.

```bash
# 1. Cheap router sweep over every first-wrong case (populates Step 1 cache)
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --diagnose-only

# 2. Review router output in evaluation/diagnostics/diagnostic_results_v3_1.html

# 3. Generate proposed fixes using cached diagnoses (zero router cost,
#    one specialist call per non-ambiguous case). Populates Step 2 cache.
#    Group C verify columns render as `—`.
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --propose-fix

# 4. Review proposed system_prompt rules in the HTML, then commit to verify.
#    Full loop reuses Steps 1+2 caches; only Step 3 (verify replay) is live.
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --skip-regression

# 5. Re-run is free — all three step caches hit, dedup'd bookkeeping only.
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --skip-regression

# To re-execute a specific step (e.g. after editing v2 prompts), opt out:
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --no-verify-cache --skip-regression
```

### End-to-end optimisation loop (cross-app)

The full loop alternates between the s7 harness (which proposes + verifies rules to improve a baseline) and `convfinqa-eval` (which measures the result against the held-out test sample). Because both scripts use the same `PROMPTS_VERSION` identifier and the prompts loader auto-discovers `v\d+(_\d+)?` modules, the version name carries through every step:

```bash
# Round 1 — improve v2 → produce v3_1
PROMPTS_VERSION=v2 VARIANT=v3_1 uv run python scripts/diagnose_failures.py
#   Writes: prompts/v3_1.py, rules_<agent>_v3_1.jsonl, case_results_v3_1.jsonl,
#           diagnostic_results_v3_1.{csv,html}, unresolved_cases_v3_1.json

# Round 1 — evaluate v3_1 vs v1/v2
PROMPTS_VERSION=v3_1 uv run convfinqa-eval
#   Writes: pydantic_predictions_v3_1.csv + dark-theme HTML
#   Prints: comparison table with v1, v2, v3_1 side-by-side

# Round 2 — improve v3_1 → produce v3_2
PROMPTS_VERSION=v3_1 VARIANT=v3_2 uv run python scripts/diagnose_failures.py
#   Loads prompts/v3_1.py (which already embeds v3_1's verified rules) as the baseline.
#   Writes a fresh v3_2 universe of artifacts.

# Round 2 — evaluate v3_2 vs all priors
PROMPTS_VERSION=v3_2 uv run convfinqa-eval
#   Comparison table now shows v1, v2, v3_1, v3_2.

# Continue iterating: --prompts-version v3_2 --variant v3_3, etc.
```

Equivalent using flags instead of env vars:

```bash
uv run python scripts/diagnose_failures.py --prompts-version v2  --variant v3_1
PROMPTS_VERSION=v3_1 uv run convfinqa-eval

uv run python scripts/diagnose_failures.py --prompts-version v3_1 --variant v3_2
PROMPTS_VERSION=v3_2 uv run convfinqa-eval
```

**Why this works** — the version name is the single source of truth across the app:

| Tool | Reads version from |
|---|---|
| `diagnose_failures.py` (input baseline) | `--prompts-version` flag → `settings.prompts_version` (`PROMPTS_VERSION` env) → `v2` fallback |
| `diagnose_failures.py` (output variant) | `--variant` flag → `settings.variant` (`VARIANT` env) → `v3_1` fallback |
| `convfinqa-eval` (focus + comparison) | `settings.prompts_version` (`PROMPTS_VERSION` env); always includes auto-discovered priors in the comparison table |
| `convfinqa-eval-api` (backend driver) | `PROMPTS_VERSION` env at process start |
| `convfinqa.prompts.load(name)` | Dynamic — any `prompts/<name>.py` module is loadable |
| `convfinqa.prompts.latest_all()` | Auto-discovers all `^v\d+(_\d+)?$` modules; powers the eval sweep |

Drop a new variant module into `prompts/` (typically by running the harness) and every script picks it up automatically. No registration, no aliases, no hardcoded lists.

### Post-loop stages (standalone, no harness invocation)

Both stages honour `--prompts-version` (input baseline) and `--variant` (output variant), so re-assembling a specific variant from hand-edited rules is just:

```bash
# Re-assemble prompts/v3_1.py from rules_<agent>_v3_1.jsonl
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --stage assemble

# Re-assemble prompts/v3_2.py from rules_<agent>_v3_2.jsonl (chained on v3_1)
uv run python scripts/diagnose_failures.py \
  --prompts-version v3_1 --variant v3_2 \
  --stage assemble

# Run the regression eval (stub — re-scores v3_1 vs v2; currently a placeholder)
uv run python scripts/diagnose_failures.py \
  --prompts-version v2 --variant v3_1 \
  --stage regression
```

### Pointing at a different input or output dir

```bash
uv run python scripts/diagnose_failures.py \
  --input evaluation/predictions/pydantic_predictions_v1.csv \
  --out-dir evaluation/v1_run \
  --prompts-version v1 --variant v1_opt \
  --limit 5
```

### Env-var overrides (preferred over CLI flags for persistent config)

```bash
RETRY_N=3                              uv run python scripts/diagnose_failures.py
LM_MAX_MODEL=deepseek-v4-flash         uv run python scripts/diagnose_failures.py --limit 1
RULES_DIR=evaluation/experimental      uv run python scripts/diagnose_failures.py --reset-rules
MAX_PRIOR_ATTEMPTS_IN_PAYLOAD=20       uv run python scripts/diagnose_failures.py
PROMPTS_VERSION=v3_1 VARIANT=v3_2      uv run python scripts/diagnose_failures.py
```

### All CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--input PATH` | `evaluation/predictions/pydantic_predictions_v2.csv` | Predictions CSV to read failing cases from. |
| `--out-dir PATH` | `evaluation` | Where to write `diagnostic_results_*` and `case_results_*`. |
| `--prompts-version` | `settings.prompts_version` (from `PROMPTS_VERSION` env) or `v2` | *Input* prompts version — the baseline being optimised. Loaded via `prompts.load(prompts_version)`. Use `v3_1`, `v3_2`, … to chain on top of a prior variant. Same name as `convfinqa-eval`'s `PROMPTS_VERSION`. |
| `--variant` | `v3_1` (`settings.variant`) | *Output* variant name. Controls the suffix on every artifact AND the generated prompts module name. Pass a new name each iteration (e.g. `--variant v3_2`). |
| `--limit N` | (none) | Truncate to the first N first-wrong cases. |
| `--diagnose-only` | off | Step 1 only — router classification, no propose, no verify, no rule writes. Mutually exclusive with `--propose-fix`. |
| `--propose-fix` | off | Step 1 + Step 2 — propose a fix per case, skip Step 3 (verify). No rule writes, no v3_1 regeneration. Group C verify columns render as `—`. Mutually exclusive with `--diagnose-only`. |
| `--no-diagnose-cache` | off | Ignore Step 1 (Diagnose) cache; re-call the router for every case. |
| `--no-propose-cache` | off | Ignore Step 2 (Propose) cache; re-call the specialist Propose LLM for every attempt. |
| `--no-verify-cache` | off | Ignore Step 3 (Verify) cache; re-run verify replays for every attempt. |
| `--stage {all,assemble,regression}` | `all` | Short-circuit to a single post-loop stage. |
| `--reset-rules` | off | Truncate `rules_<agent>_v3_1.jsonl` AND `rule_attempts_<agent>_v3_1.jsonl` for all four agents. |
| `--retry-n N` | `settings.retry_n` (1) | Total attempts cap per case (1..3). |
| `--force` | off | Reserved for resume semantics (currently no-op — `case_results` is overwritten). |
| `--skip-regression` | off | Skip the post-loop regression subprocess (local dev only). |
| `--verbose / -v` | off | DEBUG logging. |

### Outputs under `evaluation/diagnostics/`

`<variant>` below is the value of `--variant` (default `v3_1`). Each variant produces its own independent set of files.

- `diagnostic_results_<variant>.{csv,html}` (HTML uses the same dark theme + inspector-panel viewer as predictions HTML)
- `case_results_<variant>.jsonl` (also the 3-step cache file — see §Run modes)
- `rules_<agent>_<variant>.jsonl` × 4 (verified passes — source of truth for `prompts/<variant>.py`)
- `rule_attempts_<agent>_<variant>.jsonl` × 4 (pass + fail history — feeds the specialist on future runs)
- `unresolved_cases_<variant>.json`
- `src/convfinqa/prompts/<variant>.py` (generated; never hand-edited)

Full spec: [`ai_specs/s7-prompt-optimisation.md`](ai_specs/s7-prompt-optimisation.md).

## DSPy / GEPA

Run DSPy and GEPA flows via:

```bash
RUN_GEPA= uv run convfinqa-optimize
RUN_GEPA=1 GEPA_MODE=smoke uv run convfinqa-optimize
RUN_GEPA=1 GEPA_MODE=real uv run convfinqa-optimize
RUN_GEPA=1 GEPA_MODE=real RESUME_GEPA=latest uv run convfinqa-optimize
RUN_GEPA=1 GEPA_NAME=gepa_real_<ts> uv run convfinqa-optimize
```

GEPA artifacts live in `runs/<gepa_name>/`; prediction outputs live in `evaluation/predictions/` and s7 diagnostics in `evaluation/diagnostics/`.

## Frontend

```bash
cd frontend
npm run dev
```

Vite proxies these backend prefixes (`BACKEND_PREFIXES` in `frontend/vite.config.ts`, feeding both `server.proxy` and `preview.proxy`):

- `/healthz`
- `/reports`
- `/sessions`
- `/eval`
- `/admin`
- `/traces`
- `/demo`
- `/metrics`

## Quality Gates

```bash
uv run ruff check --no-fix src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
uv run pytest tests -q
uv run python -m convfinqa.tracking.gate      # offline eval-regression gate
cd frontend && npm run typecheck && npm run test:unit && npm run build
cd frontend && npm run test:e2e -- landing.spec.ts   # keyless subset; CI's e2e job
```

Every one of these runs in CI on every pull request, plus a Docker build and
`terraform fmt`/`validate`. Current state — all green:

| Gate | State |
|---|---|
| ruff check + format | clean |
| mypy (strict-ish, 72 files) | clean |
| pytest | **368 passed**, zero network calls, no API key required |
| frontend typecheck + vitest + build | clean, 162 unit tests |
| Playwright e2e (`landing.spec.ts`, keyless) | 7/7 passing in CI; full local suite (needs `DEEPSEEK_API_KEY`) is 11/11 |
| eval-regression gate | checks the s7/GEPA versions (`v1`, `v2`, `v3_1`) committed under `evaluation/predictions/`, and floor-checks the registered champion from whichever evidence its `source` used |

The **eval-regression gate** is the load-bearing one. Because prediction CSVs
are committed, it re-scores them deterministically with no API calls, and fails
the build if the champion drops below its registered floor, if any CSV's
`correct` column stops agreeing with re-scoring its own answers, or — for a
registered challenger — it prints the exact questions that flipped pass→fail.
Its champion floor check branches on the registry entry's `source`: legacy
champions (`manual`/`gepa`/`s7`) are re-scored from a full-corpus
`pydantic_predictions_<version>.csv`; champions promoted through the evalloop
path (`source: "evalloop"`, e.g. `v5`) never get that file, so they're
re-scored from their own committed test-split CSV under
`evaluation/predictions/evalloop/` instead — the same evidence the promotion
decision was made from (`comparator.load_evalloop_champion_predictions`).

Two notes on the mypy config, since both were real bugs:
`packages = ["src"]` pointed at a directory that is not a package, so every
`convfinqa.*` import resolved to `Any` and the strict settings applied to almost
nothing; and `Settings` boots with no key, so CI needs no placeholder secret —
the absence of a key is itself part of what the suite verifies.

## Notes for Contributors

- All imports go through `convfinqa.*`; no legacy root modules exist.
- Do not change `src/convfinqa/pipeline/wire_format.py` without rerunning the cached evaluation smoke.
- Do not change backend routes or SSE event shapes without updating frontend types/tests.
