# News Wake architecture

## Research question

How quickly does trading activity change after scheduled economic news?

Estimate two-stream exponential Hawkes excitation from timestamped macro announcements and actual price jumps, ideally FX intraday (Dukascopy data or equivalent public source). Use verified release times, timezone alignment, fit excitation and decay, half-life, stability, residual diagnostics and holdout likelihood vs Poisson. If intraday unavailable use real dated news and price streams at honest resolution. Include impulse response.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
