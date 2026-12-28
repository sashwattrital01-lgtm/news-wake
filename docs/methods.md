# News Wake — Methodology, Data Provenance & Schema

## 1. Research Question

**How quickly does trading activity change after scheduled economic news?**

We estimate a **two-stream exponential Hawkes point process** linking verified, timestamped U.S. macro announcements (`news`, stream 0) and sub-second spot EUR/USD price jumps (`jump`, stream 1) across 2025–2026. The analysis quantifies direct excitation, decay half-life, multi-generation cascading impulse response, stationarity, time-rescaling residual diagnostics, and out-of-sample holdout log-likelihood against both homogeneous Poisson and univariate self-exciting jump baselines.

---

## 2. Data Sources, URLs, Licensing & Timezone Alignment

| Stream | Source | Public URL | Resolution & Span | License / Rights |
| :--- | :--- | :--- | :--- | :--- |
| FOMC rate-decision statements (16) | Federal Reserve Board Press Releases JSON | `https://www.federalreserve.gov/json/ne-press.json` | Exact `2:00 PM ET` (`America/New_York` → UTC via `zoneinfo`/`tzdata`), `2025-01-29` to `2026-12-09` | U.S. Government public domain (17 U.S.C. § 105) |
| BEA GDP (23), PCE / Personal Income & Outlays (23), U.S. International Trade (24) | U.S. Bureau of Economic Analysis Release Schedule iCalendar | `https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics` | Exact UTC `DTSTART ...Z` timestamps (incl. rescheduled Oct/Nov 2025 shutdown releases), `2025-01-07` to `2026-12-23` | U.S. Government public domain (17 U.S.C. § 105) |
| Spot EUR/USD intraday trades | Kraken Public Spot Trades API (`ZEURZUSD`) | `https://api.kraken.com/0/public/Trades` | Sub-second fiat EUR/USD trade ticks across 144 paired 90-min windows (`[-30m, +60m]`) | Kraken public market data endpoint; committed snapshot stores only compact derived 10s jump candidates and 1-min profiles (no raw ticks) |

> **Dukascopy availability note:** `datafeed.dukascopy.com` returned HTTP `503 Service Unavailable` / timeout from this environment (AWS WAF throttling). Per the project brief (*"Dukascopy data or equivalent public source"*), we use Kraken's public spot `ZEURZUSD` trades endpoint, which provides real fiat-to-fiat EUR/USD execution ticks with sub-second UTC timestamps.

> **BEA 2026 title format note:** Starting February 2026, BEA's iCalendar feed changed GDP summaries from `"Gross Domestic Product, ..."` to `"GDP (Advance/Second/Third Estimate)..."`. Both patterns are handled explicitly in `engine/ingest.py`.

---

## 3. Window Construction, Controls & Anti-Leakage Design

1. **Cluster merging (zero double-counting):** Each macro release defines an observation window `[t_r − 30 min, t_r + 60 min]`. When multiple releases overlap (e.g., co-scheduled 2026 GDP and PCE releases), their windows merge into a single continuous observation window containing all release timestamps. This yields **86 official releases** across **72 non-overlapping event clusters**.
2. **Matched non-release control windows:** Each event cluster is paired with a same-weekday, exact **local `America/New_York` AND UTC clock-time** non-release control window within `±28` days (skipping DST-crossing offsets so `08:30 ET` always matches `08:30 ET`). Every control window has zero scheduled macro releases within `±4 hours`. Total snapshot: **144 paired windows** (`72` event + `72` control), **0 exclusions**.
3. **Chronological train/holdout split:** Split at `2026-04-30T12:00:00Z` (~70% train / ~30% holdout): **100 train windows** (`55` macro releases) and **44 holdout windows** (`31` macro releases). Every matched control sits strictly on the **same side** of the cutoff as its paired release.
4. **Causal 10-second jump detection:** Ticks are aggregated to regular 10-second bars with timestamp assigned to **`bar_end_ts`** so every post-release jump satisfies `t_jump > t_news` strictly (no lookahead). Log returns `r_k = 10⁴ ln(P_k / P_{k−1})` (bps) are standardized by a **leak-free robust scale** `σ_slot = 1.4826 × MAD` computed **strictly from training control windows and training pre-release bars** grouped by ET clock slot:
   - `08:30 ET`: `0.5226 bps`
   - `10:00 ET`: `0.3848 bps`
   - `14:00 ET`: `0.3797 bps`
   - Global fallback: `0.5081 bps`
   All candidate jump bars with `|z| ≥ 2.0` (**10,576 candidates**) are stored compactly in `data/processed/windows.json` (total `data/processed/` size ≈ `1.04 MB`).

---

## 4. Two-Stream Exponential Hawkes Mathematics

Time is measured in **minutes**. Let stream `0 = news` and stream `1 = jump`. For independent observation windows `[0, T_w]`, the conditional intensity of destination stream `d ∈ {0, 1}` is:

$$\lambda_d(t) = \mu_d + \sum_{s \in \{0, 1\}} \sum_{t_k^{(s)} < t} \alpha_{ds} \exp\!\big(-\beta_{ds}\,(t - t_k^{(s)})\big)$$

- **Exact log-likelihood:** $\ell_d = \sum_w \left[ \sum_{t_i^{(d)} \in [0, T_w]} \log \lambda_d(t_i^{(d)}) - \int_0^{T_w} \lambda_d(s)\,ds \right]$
- **Optimization:** Exact `O(N)` recursive state `R_{ds}(t)` and analytical decay derivative `D_{ds}(t) = ∂R_{ds}/∂β_{ds}` with multi-start `L-BFGS-B`. Simultaneous timestamps are grouped before state updates so no event excites itself. Weak stabilizer `0.5 × 10⁻⁴ × (log β)²` prevents flat-likelihood drift when `α → 0`; **all reported log-likelihoods and information criteria are strictly unpenalized**.
- **Derived quantities:**
  - **Branching matrix:** $K_{ds} = \alpha_{ds} / \beta_{ds}$ (direct expected offspring in `d` per event in `s`)
  - **Half-life:** $t_{1/2}^{(ds)} = \ln(2) / \beta_{ds}$ (minutes)
  - **Spectral radius & stability:** $\rho(K) = \max |\lambda_i(K)|$; stationary/subcritical iff $\rho(K) < 1$
  - **Total cascading offspring matrix:** $M = (I - K)^{-1} K$ (Leontief inverse when $\rho(K) < 1$)
- **Matrix Volterra Impulse Response Function (IRF):**
  $$R(\tau) = \Phi(\tau) + \int_0^\tau \Phi(\tau - u)\,R(u)\,du, \qquad \Phi_{ds}(\tau) = \alpha_{ds} e^{-\beta_{ds}\tau}$$
  Solved deterministically with the trapezoidal rule (`dt = 0.05 min`). Verified in `tests/test_hawkes_math.py` so $\int_0^\infty R(\tau)\,d\tau$ matches $(I - K)^{-1} K$.
- **Residual diagnostics (Ogata 1988):** Exact analytical compensator inter-arrival integrals $\tau_i^{(d)} = \int_{t_{i-1}}^{t_i} \lambda_d(s)\,ds$ tested against $\mathrm{Exp}(1)$ via Kolmogorov-Smirnov (`ks_stat`, `ks_pvalue`), mean/std, and lag-1 autocorrelation of $u_i = 1 - e^{-\tau_i}$.

---

## 5. Key Empirical Results (`jump_sigma = 3.0σ`, `paired`)

- **Timing verification audit:** Pre-release `0.166 jumps/min`, matched controls `0.224 jumps/min`, release minute `2.326 jumps/min` (**`10.39×` surge** in the first 60 seconds after official release), first 10 minutes `0.907 jumps/min`.
- **Granger falsification check:** Estimated reverse excitation `jump → news` is `0.000` (`alpha[0][1] = 0.0`), confirming scheduled macro announcements do not react to EUR/USD jumps.

| Category | Train / Holdout News | Train / Holdout Jumps | `K₁₀` (jumps/news) | `t½(1,0)` (min) | Holdout `ΔLL` vs Poisson | Holdout `ΔLL` vs Univariate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All releases | `55 / 31` | `3,979 / 800` | `3.125` | `0.80` | `+1,226.36` | `+51.07` |
| FOMC | `11 / 5` | `1,386 / 528` | `9.075` | `1.35` | `+537.63` | `+45.85` |
| PCE | `19 / 18` | `1,023 / 185` | `2.885` | `0.72` | `+258.88` | `+21.90` |
| GDP | `19 / 18` | `1,062 / 185` | `2.300` | `0.75` | `+279.52` | `+26.28` |
| Trade | `16 / 8` | `1,037 / 87` | `1.334` | `0.63` | `+285.36` | `+1.63` |

---

## 6. `extra.impulse_response` Schema

`analyze(params)["extra"]["impulse_response"]` exposes all four `(source, destination)` impulse responses:

```json
{
  "units": {"tau": "min", "response": "events/min", "integral": "events"},
  "horizon_min": 30.0,
  "dt_min": 0.05,
  "output_step_min": 0.5,
  "pairs": {
    "news_to_news":  {"source": "news", "destination": "news", "alpha": 0.0, "beta": 0.94, "half_life_min": null, "branching_k": 0.0, "total_offspring": 0.0, "direct": [{"tau_min": 0.0, "rate": 0.0}], "total": [{"tau_min": 0.0, "rate": 0.0}]},
    "jump_to_news":  {"source": "jump", "destination": "news", "...": "..."},
    "news_to_jump":  {"source": "news", "destination": "jump", "...": "..."},
    "jump_to_jump":  {"source": "jump", "destination": "jump", "...": "..."}
  }
}
```

- `direct`: first-generation kernel $\Phi_{ds}(\tau)$ in `events/min`.
- `total`: full cascading Volterra IRF $R_{ds}(\tau)$ in `events/min`.
- `half_life_min`: `null` when `alpha == 0.0`.
- `total_offspring`: `null` when non-stationary (`ρ(K) ≥ 1`).

---

## 7. Rebuild & Verification Commands

```powershell
# Setup environment (Python 3.11)
uv sync --python 3.11

# Rebuild snapshot from public APIs (cached in data/raw/)
uv run --locked python -m engine.build
# Force re-download:
uv run --locked python -m engine.build --refresh

# Verification checks
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python ../work/studies-1228/audit.py --core
```

---

## 8. Limitations

1. **Venue scope:** Kraken `ZEURZUSD` is a single public fiat EUR/USD venue, lighter than interbank EBS/Dukascopy liquidity during quiet minutes; 10-second aggregation reduces bid-ask bounce but coarsens sub-10-second reactions.
2. **Release coverage:** Official BLS pages (`empsit` NFP / `cpi`) returned HTTP `403` to automated clients and are excluded rather than scraped or bypassed. The dataset covers FOMC statements plus BEA GDP, PCE, and Trade releases.
3. **Single-exponential kernel & Ogata KS:** Holdout jump residuals achieve mean ≈ `1.06` and std ≈ `1.04` (close to `Exp(1)`), while KS `D` ≈ `0.11` (`p < 0.01`) indicates mild remaining power-law tail / intraday non-stationarity and FOMC press-conference (`+30m`) secondary bursts not captured by a single exponential kernel.
4. **Infinite vs finite offspring:** `M₁₀ = ((I − K)⁻¹ K)₁₀` is an infinite-horizon stationary quantity; in `rows`, `obs_excess_30m` is compared apples-to-apples against `hawkes_exp_excess_30m` ($\int_0^{30} R_{10}(\tau)\,d\tau$).
5. **Scheduled news residuals:** Stream `0` (`news`) is deterministic and exogenous; its Ogata KS statistic is intentionally reported as a diagnostic note rather than expected to follow `Exp(1)`.
6. **Co-scheduled releases:** BEA co-scheduled several 2026 GDP and PCE releases at the same timestamp, so category subsets (`gdp`, `pce`) share those overlapping windows; `all` deduplicates every window so no price jump is ever double-counted.
