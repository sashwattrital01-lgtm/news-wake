# News Wake
 
 ## Research question

How quickly does trading activity change after scheduled economic news?

Estimate two-stream exponential Hawkes excitation from timestamped macro announcements and actual price jumps, ideally FX intraday (Dukascopy data or equivalent public source). Use verified release times, timezone alignment, fit excitation and decay, half-life, stability, residual diagnostics and holdout likelihood vs Poisson. If intraday unavailable use real dated news and price streams at honest resolution. Include impulse response.
 
 [Project brief](https://www.instagram.com/p/DcjNI5sjfrL/) · Information diffusion · Antigravity
 
 ## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.


 ## Integration checks
 
 Use branch `feat/analytics`. Keep the trained demo compact, CPU only, offline, and quick. Set `[tool.uv] package = false`. If PyTorch is necessary use a CPU wheel index with uv. Test `uv run --locked python verify_analysis.py --core`. Default and neighboring settings must have evidence and chart points. Expose impulse response by source and destination in `extra` and document the exact schema. Document source citations, dependencies and data rights. Only use permitted evidence for distribution. Supply original code and validation. Do not edit outside this repository, build UI, edit service.py, or publish.
 
 ## Module log
 
 ### Analytical base (`feat/analytics`, completed 2026-12-28)

 - **Modules:**
   - `engine/__init__.py`: exports `catalog()` and `analyze(params)`.
   - `engine/ingest.py`: public ingestion with timeouts, retries, exponential backoff, and raw caching (`data/raw/`): Federal Reserve FOMC JSON (`ne-press.json`), BEA official iCalendar (`online-calendar-subscription.ics`, handling both pre- and post-Feb 2026 GDP titles), and Kraken spot EUR/USD tick trades (`ZEURZUSD`).
   - `engine/hawkes.py`: exact `O(N)` two-stream exponential Hawkes recursive log-likelihood and analytical gradients (pre-merged windows, multi-start `L-BFGS-B`), homogeneous Poisson baseline, univariate jump Hawkes baseline, matrix Volterra renewal IRF solver across all 4 `(source, destination)` pairs, Leontief total offspring matrix `(I - K)^-1 K`, and Ogata (1988) time-rescaling diagnostics.
   - `engine/build.py`: repeatable `uv run --locked python -m engine.build` (`--refresh` to re-download), merging overlapping release windows, pairing same-weekday ET-and-UTC exact clock-time control windows inside each split, computing leak-free training-only `1.4826×MAD` scale by ET clock slot, emitting compact `data/processed/{releases,windows,eda,manifest}.json` (`~1.04 MB`, `0` exclusions).
   - `engine/core.py`: strictly offline `catalog()` and `analyze(params)` with parameter validation (`ValueError`), deterministic cached fitting per `(category, jump_sigma, sample)`, exact exposure-normalized empirical excess curves, and full `extra.impulse_response` output.
   - `docs/methods.md`: full math, URLs, licensing, Dukascopy HTTP 503 fallback note, `extra.impulse_response` schema, rebuild instructions, and limitations.
   - `tests/`: `test_hawkes_math.py`, `test_data_integrity.py`, `test_engine_api.py` (`11` tests).
 - **Data dates & snapshot:** `2025-01-07` to `2026-12-23` (chronological split at `2026-04-30T12:00:00Z`). `86` verified macro releases (`16` FOMC, `23` GDP, `23` PCE, `24` Trade) in `72` non-overlapping event clusters + `72` matched DST-exact control windows (`144` total, `100` train / `44` holdout, `10,576` candidate jumps `≥2σ`).
 - **Controls (`catalog()["controls"]`):** `category` (`select`: `all|fomc|gdp|pce|trade`, default `all`), `jump_sigma` (`range`: `2.0..4.5` step `0.5`, default `3.0` `σ`), `sample` (`select`: `paired|events_only`, default `paired`), `horizon_min` (`range`: `10..60` step `5`, default `30` `min`), `irf_pair` (`select`: `news_to_jump|jump_to_jump|news_to_news|jump_to_news`, default `news_to_jump`).
 - **Actual default metrics (`all`, `3.0σ`, `paired`):**
   - `News→Jump branching`: `3.125 jumps/news` (total infinite-horizon cascading offspring `M₁₀ = 26.03`, `μ₁ = 0.054/min`).
   - `News→Jump half-life`: `0.80 min` (`Jump→Jump` half-life `3.79 min`).
   - `Holdout ΔLL vs Poisson`: `+1226.36 nats` (`+51.07 nats` vs univariate jump Hawkes across `800` holdout jumps).
   - `Spectral radius ρ(K)`: `0.880` (stationary; reverse `jump→news` excitation `0.000`).
   - Timing audit: release minute `2.3256 jumps/min` vs matched controls `0.2239 jumps/min` (`10.39×` surge).
 - **Extra schema:** `extra.impulse_response` holds `units`, `horizon_min`, `dt_min`, `output_step_min`, and `pairs.{news_to_news, jump_to_news, news_to_jump, jump_to_jump}` each with `source`, `destination`, `alpha`, `beta`, `half_life_min`, `branching_k`, `total_offspring`, `direct`, and `total` (full schema in `docs/methods.md`).
 - **No custom FastAPI routes** required (`custom_routes` omitted; common service endpoints suffice).
 - **Refresh & verification commands:**
   - `uv sync --python 3.11`
   - `uv run --locked python -m engine.build` (`--refresh` for live re-fetch)
   - `uv run --locked pytest -q` → `11 passed`
   - `uv run --locked ruff check .` → `All checks passed!`
   - `uv run --locked ruff format --check .` → clean
   - `uv run --locked python verify_analysis.py --core` → `PASS news-wake 21.85 sec`, `unchanged []`
 - **Limitations:** Kraken single-venue spot EUR/USD liquidity and 10s bar resolution; Dukascopy HTTP 503 and BLS HTTP 403 excluded without bypass; single-exponential kernel leaves mild residual KS deviation (`D ≈ 0.11`) from heavy-tailed/FOMC press-conference (`+30m`) secondary bursts; co-scheduled 2026 GDP/PCE releases share cluster windows inside category subsets (deduplicated in `all`).

## Service integration

Verified 819b8c1 with the FastAPI service on 28 December 2026. The 24 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. The project-specific controls and results are in `Experience.tsx`. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 24 Python tests and 6 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
