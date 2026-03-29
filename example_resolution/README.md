# Worked Example: Signal Resolution

This directory contains a complete worked example of the Post Fiat Signal Resolution Protocol.

## Files

| File | Description |
|------|-------------|
| `signals.json` | 12 crypto signals (BTC/ETH/SOL/LINK) with mixed actions (EXECUTE/WITHHOLD/INVERT) |
| `prices.csv` | Hourly price data for all 4 symbols, March 19-21 2026 |
| `resolution_report.json` | Output from `resolve_signals.py` — the complete resolution report |

## Reproduce

```bash
python resolve_signals.py example_resolution/signals.json example_resolution/prices.csv --json --include-signals
```

## What the example demonstrates

1. **Mixed actions**: EXECUTE (standard), WITHHOLD (abstention during SYSTEMIC), INVERT (weak symbol with metadata)
2. **4 symbols**: BTC, ETH, SOL, LINK — per-symbol breakdown in report
3. **Brier decomposition**: Reliability, resolution, uncertainty with checksum identity
4. **Karma accounting**: Per-signal karma, predicted vs realized, prediction error
5. **Reputation Score v2**: All 7 components computed, grade assigned
6. **Confidence-weighted accuracy**: CW vs binary accuracy delta
7. **Limitations**: Auto-detected (small sample in this case)

## Expected output

- 12/12 signals resolved (100% resolution rate)
- Grade D (small sample, 50% accuracy — expected for 12 signals)
- Calibration quality high (0.86) — confidence was well-calibrated
- Monotonicity passed — accuracy weakly increases with confidence
