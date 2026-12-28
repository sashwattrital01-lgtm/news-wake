# News Wake

**Information diffusion · How quickly does trading activity change after scheduled economic news?**

Economic announcements and price jumps can cluster in time. This study measures the estimated response after an event and checks whether that structure improves forecasts on later observations.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![News Wake dashboard showing after the announcement for the default scenario](docs/desktop.png)

## What the default run shows

In the paired sample the estimated news-to-jump half-life was 0.80 minutes. The model beat the Poisson benchmark on held-out log likelihood, though residual clustering remained.

| Measure | Result |
| --- | ---: |
| News→Jump branching | 3.125 jumps/news |
| News→Jump half-life | 0.8 min |
| Holdout ΔLL vs Poisson | 1,226.36 nats |
| Spectral radius ρ(K) | 0.88 ratio |

`category=all` · `jump_sigma=3.0` · `sample=paired` · `horizon_min=30` · `irf_pair=news_to_jump`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/news-wake.git
cd news-wake
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t news-wake .
docker run --rm -p 127.0.0.1:8000:8000 news-wake
```

## Method and scope

The two-stream Hawkes fit uses official release times and jumps in ten-second Kraken EUR/USD bars. For an exponential response with decay β the half-life is ln(2) / β. The venue is a proxy for the broader currency market. Timing alone does not identify a causal effect.

**Data** · [Federal Reserve FOMC JSON, BEA Release Schedule ICS, and Kraken Spot EUR/USD Trades API (ZEURZUSD)](https://www.federalreserve.gov/json/ne-press.json)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

Choose an event stream and compare the estimated response to a normal period as elapsed time increases.

In the paired sample the estimated news-to-jump half-life was 0.80 minutes. The model beat the Poisson benchmark on held-out log likelihood, though residual clustering remained.

The two-stream Hawkes fit uses official release times and jumps in ten-second Kraken EUR/USD bars. For an exponential response with decay β the half-life is ln(2) / β. The venue is a proxy for the broader currency market. Timing alone does not identify a causal effect.

## How the pieces connect

```mermaid
flowchart LR
    A["Macro releases and prices"] --> B["Validate and prepare"]
    B --> C["After the announcement"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **24 Python tests** and **6 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
