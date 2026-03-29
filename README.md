# Post Fiat Signal Resolution Protocol

Canonical scoring contract for the Post Fiat network. Defines how signals emitted under [pf-signal-schema](https://github.com/sendoeth/pf-signal-schema) are resolved against realized price outcomes, decomposed into calibration metrics, and aggregated into Producer Reputation Scores.

## Why this exists

The signal schema defines **what** a producer emits. This protocol defines **how** those emissions are scored. Any consumer can run `resolve_signals.py` against a batch of signals + price data and get identical, deterministic results. No producer-specific context needed.

## Contents

| File | Description |
|------|-------------|
| `resolution_protocol.json` | JSON Schema (draft 2020-12) defining the resolution report format |
| `reputation_formula.json` | JSON Schema defining the 7-component Producer Reputation Score formula |
| `resolve_signals.py` | Standalone CLI + library — resolves signals, computes metrics, outputs reports |
| `example_resolution/` | Worked example with 12 signals, price CSV, and generated report |
| `tests/` | 113 tests covering all components |

## Quick start

```bash
# Resolve signals against price data
python resolve_signals.py signals.json prices.csv

# JSON output
python resolve_signals.py signals.json prices.csv --json

# Save to file with per-signal details
python resolve_signals.py signals.json prices.csv -o report.json --include-signals

# Validate output against schema
python resolve_signals.py signals.json prices.csv --validate
```

### Input formats

**signals.json** — array of signals conforming to [pf-signal-schema](https://github.com/sendoeth/pf-signal-schema):
```json
[
  {
    "signal_id": "pfs-btc-20260319-0000",
    "symbol": "BTC",
    "direction": "bullish",
    "confidence": 0.58,
    "horizon_hours": 24,
    "timestamp": "2026-03-19T00:00:00Z",
    "action": "EXECUTE"
  }
]
```

**prices.csv** — timestamped prices:
```csv
timestamp,symbol,price
2026-03-19T00:00:00Z,BTC,84250.50
2026-03-19T01:00:00Z,BTC,84310.20
```

## Resolution protocol

Each signal is resolved by:

1. **Match prices** — find entry price at `timestamp` and exit price at `timestamp + horizon_hours`
2. **Determine direction** — `bullish` if exit >= entry, `bearish` otherwise
3. **Score** — compute per-signal Brier score `(confidence - outcome)^2` and karma `confidence * (2*outcome - 1)`
4. **Aggregate** — Murphy-Winkler Brier decomposition, Wilson CIs, confidence-weighted accuracy, karma accounting

### Brier decomposition

```
brier_score = reliability - resolution + uncertainty
```

| Component | Meaning | Better when |
|-----------|---------|-------------|
| Reliability | Calibration error | Lower |
| Resolution | Discrimination power | Higher |
| Uncertainty | Base rate entropy | Fixed |

### Karma formula

```
per_signal_karma = confidence * (2 * outcome - 1)
```

- Correct at 0.8 confidence → +0.8 karma
- Wrong at 0.8 confidence → -0.8 karma
- Rewards confident correct calls, penalizes confident wrong calls

## Reputation Score v2

Seven-component weighted composite (defined in `reputation_formula.json`):

| Component | Weight | Formula | Perfect when |
|-----------|--------|---------|--------------|
| Calibration quality | 0.20 | `max(0, 1 - reliability*4)` | reliability = 0 |
| Binary accuracy | 0.15 | `(accuracy - 0.50) / 0.20` | accuracy >= 70% |
| CW accuracy | 0.20 | `(cw_accuracy - 0.50) / 0.20` | cw_accuracy >= 70% |
| Abstention discipline | 0.10 | `withhold_count / total` | Producer withholds when appropriate |
| Confidence sharpness | 0.10 | `sharpness / 0.05` | Varied confidence levels |
| Karma validation | 0.10 | `ratio(predicted, realized)` | Predicted ~= realized |
| Calibration monotonicity | 0.15 | `1.0 if monotonic else 0.0` | Higher confidence = higher accuracy |

### Grades

| Grade | Min score | Meaning |
|-------|-----------|---------|
| A | 0.80 | Exceptional — strong calibration, 65%+ accuracy |
| B | 0.65 | Good — reliable calibration, 55%+ accuracy |
| C | 0.50 | Average — adequate calibration, ~50% accuracy |
| D | 0.35 | Below average — calibration issues |
| F | 0.00 | Poor — significant failures |

## Relationship to pf-signal-schema

```
pf-signal-schema          pf-resolution-protocol
─────────────────         ──────────────────────
Defines signals    →      Resolves signals against prices
"what to emit"           "how to score"
JSON Schema              JSON Schema + CLI
v1.0.0                   v1.0.0
```

Signals must conform to pf-signal-schema v1.0.0. Resolution reports conform to resolution_protocol.json. The two schemas share field definitions (signal_id, symbol, direction, confidence, horizon_hours, timestamp, action) to ensure compatibility.

## Running tests

```bash
pip install pytest jsonschema
python -m pytest tests/ -v
```

113 tests across 18 test classes covering:
- Wilson CI computation
- Brier decomposition (Murphy-Winkler identity)
- Calibration slope regression
- Karma formula at all confidence levels
- Confidence-weighted accuracy
- Calibration monotonicity
- Price data loading and querying
- Signal resolution (bullish/bearish, correct/wrong)
- Report generation (all fields)
- Reputation Score (7 components, grade thresholds, weighted sum)
- Limitations detection (small sample, symbol concentration, resolution gaps)
- Schema validation (both JSON schemas)
- CLI interface (7 argument combinations)
- Cross-schema compatibility with pf-signal-schema
- Edge cases (flat prices, single signals, malformed input)
- Karma cumulative accounting

## Design decisions

1. **Pure Python** — no numpy/scipy required. Anyone can run it.
2. **Deterministic** — same inputs always produce same outputs. No random seeds in core logic.
3. **Self-validating** — output can be validated against its own schema via `--validate`.
4. **Companion, not replacement** — this scores signals, it doesnt emit them. Producers use pf-signal-schema; consumers use this protocol to evaluate producers.
5. **Reputation is a formula, not a model** — the reputation score is a transparent weighted linear combination. No hidden weights, no ML, no opaque scoring. Every component's formula is published in `reputation_formula.json`.

## Limitations

Documented in every resolution report under the `limitations` field:

- **RESOLUTION_GAP** — signals without matching price data are excluded
- **SYMBOL_CONCENTRATION** — single-symbol dominance biases aggregate metrics
- **SMALL_SAMPLE** — fewer than 100 signals means wide CIs and unstable estimates

## License

Public domain. Use freely.
