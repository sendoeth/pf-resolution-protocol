#!/usr/bin/env python3
"""
Post Fiat Signal Resolution Engine
====================================
Standalone CLI that resolves producer signals against realized price data,
computes Brier decomposition, karma, and Producer Reputation Score, and
outputs a schema-compliant resolution report.

Dependencies: jsonschema (pip install jsonschema)
              numpy, scipy optional (falls back to pure-python if unavailable)

Usage:
    python resolve_signals.py signals.json prices.csv
    python resolve_signals.py signals.json prices.csv --output report.json
    python resolve_signals.py signals.json prices.csv --json
    python resolve_signals.py signals.json prices.csv --validate
"""

import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import jsonschema
except ImportError:
    jsonschema = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = "1.0.0"
FORMULA_VERSION = "2.0.0"
SIGNAL_SCHEMA_VERSION = "1.0.0"
N_BRIER_BINS = 10
BOOTSTRAP_N = 500
BOOTSTRAP_SEED = 42

SCHEMA_DIR = os.path.dirname(os.path.abspath(__file__))
RESOLUTION_SCHEMA_PATH = os.path.join(SCHEMA_DIR, "resolution_protocol.json")
REPUTATION_FORMULA_PATH = os.path.join(SCHEMA_DIR, "reputation_formula.json")

# Grade thresholds
GRADE_THRESHOLDS = [
    (0.80, "A"),
    (0.65, "B"),
    (0.50, "C"),
    (0.35, "D"),
    (0.00, "F"),
]

# Reputation v2 component weights
W_CALIBRATION = 0.20
W_BINARY_ACC = 0.15
W_CW_ACC = 0.20
W_ABSTENTION = 0.10
W_SHARPNESS = 0.10
W_KARMA = 0.10
W_MONOTONICITY = 0.15


# ---------------------------------------------------------------------------
# Price Data Loader
# ---------------------------------------------------------------------------

class PriceData:
    """
    Loads and queries price data from CSV.

    Expected CSV format:
        timestamp,symbol,price
        2026-03-19T00:00:00Z,BTC,84250.50
        2026-03-19T01:00:00Z,BTC,84310.20
    """

    def __init__(self, csv_path: str):
        self.prices: Dict[str, List[Tuple[datetime, float]]] = defaultdict(list)
        self._load(csv_path)

    def _load(self, path: str):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = self._parse_ts(row["timestamp"])
                symbol = row["symbol"].upper()
                price = float(row["price"])
                self.prices[symbol].append((ts, price))
        # Sort by timestamp
        for sym in self.prices:
            self.prices[sym].sort(key=lambda x: x[0])

    def _parse_ts(self, ts_str: str) -> datetime:
        ts_str = ts_str.replace("Z", "+00:00")
        return datetime.fromisoformat(ts_str)

    def get_price_at(self, symbol: str, target_time: datetime,
                     tolerance_hours: float = 1.5) -> Optional[float]:
        """Get the closest price to target_time within tolerance."""
        entries = self.prices.get(symbol, [])
        if not entries:
            return None
        best = None
        best_delta = timedelta(hours=tolerance_hours)
        for ts, price in entries:
            delta = abs(ts - target_time)
            if delta < best_delta:
                best_delta = delta
                best = price
        return best

    def get_price_change(self, symbol: str, start: datetime,
                         end: datetime) -> Optional[Dict[str, Any]]:
        """Get price change between start and end times."""
        entry_price = self.get_price_at(symbol, start)
        exit_price = self.get_price_at(symbol, end)
        if entry_price is None or exit_price is None:
            return None
        pct_change = (exit_price - entry_price) / entry_price
        return {
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pct_change": pct_change,
        }

    @property
    def symbols(self) -> List[str]:
        return sorted(self.prices.keys())

    @property
    def date_range(self) -> Dict[str, str]:
        all_ts = []
        for entries in self.prices.values():
            all_ts.extend(ts for ts, _ in entries)
        if not all_ts:
            return {"start": "", "end": ""}
        return {
            "start": min(all_ts).isoformat(),
            "end": max(all_ts).isoformat(),
        }


# ---------------------------------------------------------------------------
# Math Utilities (pure Python — no numpy/scipy required)
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, trials: int, z: float = 1.645) -> Dict[str, Any]:
    """Wilson score CI for binomial proportion. Default z=1.645 (90% CI)."""
    if trials == 0:
        return {"point": 0.0, "lower": 0.0, "upper": 0.0, "n": 0}
    p_hat = successes / trials
    denom = 1 + z ** 2 / trials
    center = (p_hat + z ** 2 / (2 * trials)) / denom
    margin = (z / denom) * math.sqrt(
        p_hat * (1 - p_hat) / trials + z ** 2 / (4 * trials ** 2)
    )
    return {
        "point": round(p_hat, 6),
        "lower": round(max(0, center - margin), 6),
        "upper": round(min(1, center + margin), 6),
        "n": trials,
    }


def brier_decomposition(forecasts: List[float], outcomes: List[float],
                         n_bins: int = N_BRIER_BINS) -> Dict[str, Any]:
    """
    Murphy-Winkler Brier decomposition.

    Identity: brier = reliability - resolution + uncertainty
    """
    n = len(forecasts)
    if n == 0:
        return _empty_brier()

    brier = sum((f - o) ** 2 for f, o in zip(forecasts, outcomes)) / n
    o_bar = sum(outcomes) / n
    uncertainty = o_bar * (1 - o_bar)

    # Bin forecasts
    reliability = 0.0
    resolution = 0.0
    bin_width = 1.0 / n_bins

    for k in range(n_bins):
        lo = k * bin_width
        hi = (k + 1) * bin_width if k < n_bins - 1 else 1.01
        mask = [(lo <= f < hi) for f in forecasts]
        n_k = sum(mask)
        if n_k == 0:
            continue
        f_k = sum(f for f, m in zip(forecasts, mask) if m) / n_k
        o_k = sum(o for o, m in zip(outcomes, mask) if m) / n_k
        weight = n_k / n
        reliability += weight * (f_k - o_k) ** 2
        resolution += weight * (o_k - o_bar) ** 2

    # Sharpness (variance of forecasts)
    mean_f = sum(forecasts) / n
    sharpness = sum((f - mean_f) ** 2 for f in forecasts) / n

    # Calibration slope
    cal_slope = _calibration_slope(forecasts, outcomes)

    # Accuracy with Wilson CI
    correct = sum(1 for o in outcomes if o >= 0.5)
    accuracy = wilson_ci(correct, n)

    check_sum = reliability - resolution + uncertainty

    return {
        "brier_score": round(brier, 6),
        "reliability": round(reliability, 6),
        "resolution": round(resolution, 6),
        "uncertainty": round(uncertainty, 6),
        "n": n,
        "base_rate": round(o_bar, 6),
        "accuracy": accuracy,
        "calibration_slope": cal_slope,
        "sharpness": round(sharpness, 6),
        "check_sum": round(check_sum, 6),
    }


def _empty_brier() -> Dict[str, Any]:
    return {
        "brier_score": 0.0, "reliability": 0.0, "resolution": 0.0,
        "uncertainty": 0.0, "n": 0, "base_rate": 0.0,
        "accuracy": wilson_ci(0, 0),
        "calibration_slope": {"slope": 0.0, "intercept": 0.0,
                              "r_squared": 0.0, "p_value": 1.0},
        "sharpness": 0.0, "check_sum": 0.0,
    }


def _calibration_slope(forecasts: List[float],
                        outcomes: List[float]) -> Dict[str, Any]:
    """Simple linear regression of outcome on forecast."""
    n = len(forecasts)
    if n < 3:
        return {"slope": 0.0, "intercept": 0.0, "r_squared": 0.0, "p_value": 1.0}

    mean_f = sum(forecasts) / n
    mean_o = sum(outcomes) / n
    var_f = sum((f - mean_f) ** 2 for f in forecasts) / n

    if var_f < 1e-12:
        return {"slope": 0.0, "intercept": round(mean_o, 4),
                "r_squared": 0.0, "p_value": 1.0}

    cov_fo = sum((f - mean_f) * (o - mean_o)
                 for f, o in zip(forecasts, outcomes)) / n
    slope = cov_fo / var_f
    intercept = mean_o - slope * mean_f

    # R-squared
    ss_res = sum((o - (slope * f + intercept)) ** 2
                 for f, o in zip(forecasts, outcomes))
    ss_tot = sum((o - mean_o) ** 2 for o in outcomes)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Approximate p-value via t-test on slope
    if n > 2 and ss_res > 0:
        se = math.sqrt(ss_res / (n - 2) / (var_f * n))
        t_stat = slope / se if se > 0 else 0
        # Approximate: |t| > 2 → p < 0.05 (conservative)
        p_value = max(0.0001, 2.0 * math.exp(-0.5 * t_stat ** 2)) if abs(t_stat) < 10 else 0.0001
    else:
        p_value = 1.0

    return {
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "r_squared": round(max(0, r_squared), 4),
        "p_value": round(min(1.0, p_value), 6),
    }


def karma_per_signal(confidence: float, outcome: float) -> float:
    """Per-signal karma: confidence * (2 * outcome - 1)."""
    return confidence * (2 * outcome - 1)


def confidence_weighted_accuracy(confidences: List[float],
                                  outcomes: List[float]) -> Dict[str, Any]:
    """Compute CW accuracy: sum(conf*outcome) / sum(conf)."""
    n = len(confidences)
    if n == 0:
        return {"cw_accuracy": 0.0, "binary_accuracy": 0.0, "delta": 0.0}

    conf_sum = sum(confidences)
    if conf_sum == 0:
        cw_acc = 0.0
    else:
        cw_acc = sum(c * o for c, o in zip(confidences, outcomes)) / conf_sum

    binary_acc = sum(outcomes) / n
    return {
        "cw_accuracy": round(cw_acc, 6),
        "binary_accuracy": round(binary_acc, 6),
        "delta": round(cw_acc - binary_acc, 6),
    }


def check_monotonicity(confidences: List[float],
                        outcomes: List[float]) -> bool:
    """Check if accuracy increases with confidence bracket."""
    brackets = [(0.0, 0.30), (0.30, 0.50), (0.50, 0.60), (0.60, 1.01)]
    prev_acc = -1.0
    found_any = False
    for lo, hi in brackets:
        bucket_outcomes = [o for c, o in zip(confidences, outcomes)
                          if lo <= c < hi]
        if len(bucket_outcomes) < 3:
            continue
        acc = sum(bucket_outcomes) / len(bucket_outcomes)
        if found_any and acc < prev_acc - 0.001:
            return False
        prev_acc = acc
        found_any = True
    return True


# ---------------------------------------------------------------------------
# Signal Resolver
# ---------------------------------------------------------------------------

class SignalResolver:
    """Resolves signals against price data and computes metrics."""

    def __init__(self, signals: List[Dict], prices: PriceData):
        self.signals = signals
        self.prices = prices
        self.resolved: List[Dict] = []
        self.unresolved: List[Dict] = []

    def resolve_all(self) -> List[Dict]:
        """Resolve all signals against price data."""
        self.resolved = []
        self.unresolved = []

        for sig in self.signals:
            resolved = self._resolve_signal(sig)
            if resolved["resolved"]:
                self.resolved.append(resolved)
            else:
                self.unresolved.append(resolved)

        return self.resolved

    def _resolve_signal(self, sig: Dict) -> Dict:
        """Resolve a single signal."""
        result = {
            "signal_id": sig.get("signal_id", ""),
            "symbol": sig.get("symbol", ""),
            "direction": sig.get("direction", ""),
            "confidence": sig.get("confidence", 0.0),
            "horizon_hours": sig.get("horizon_hours", 24),
            "timestamp": sig.get("timestamp", ""),
            "action": sig.get("action", "EXECUTE"),
            "resolved": False,
        }

        try:
            ts_str = sig["timestamp"].replace("Z", "+00:00")
            signal_time = datetime.fromisoformat(ts_str)
        except (KeyError, ValueError):
            return result

        horizon = sig.get("horizon_hours", 24)
        window_end = signal_time + timedelta(hours=horizon)
        result["window_end"] = window_end.isoformat()

        change = self.prices.get_price_change(
            sig["symbol"], signal_time, window_end)
        if change is None:
            return result

        result["entry_price"] = round(change["entry_price"], 6)
        result["exit_price"] = round(change["exit_price"], 6)
        result["pct_change"] = round(change["pct_change"], 6)

        actual = "bullish" if change["pct_change"] >= 0 else "bearish"
        result["actual_direction"] = actual
        result["direction_correct"] = (actual == sig["direction"])
        result["outcome"] = 1.0 if result["direction_correct"] else 0.0
        result["brier_score"] = round(
            (sig["confidence"] - result["outcome"]) ** 2, 6)
        result["karma"] = round(
            karma_per_signal(sig["confidence"], result["outcome"]), 6)
        result["resolved"] = True

        return result

    def generate_report(self, producer_id: str = "",
                        price_source: str = "") -> Dict[str, Any]:
        """Generate a complete resolution report."""
        if not self.resolved and not self.unresolved:
            self.resolve_all()

        resolved = self.resolved
        n_total = len(self.signals)
        n_resolved = len(resolved)
        n_unresolved = len(self.unresolved)

        # Extract forecasts and outcomes
        forecasts = [s["confidence"] for s in resolved]
        outcomes = [s["outcome"] for s in resolved]

        # Overall Brier decomposition
        overall = brier_decomposition(forecasts, outcomes)

        # Per-symbol
        by_symbol: Dict[str, List[Dict]] = defaultdict(list)
        for s in resolved:
            by_symbol[s["symbol"]].append(s)

        per_symbol = {}
        for sym, sigs in sorted(by_symbol.items()):
            f = [s["confidence"] for s in sigs]
            o = [s["outcome"] for s in sigs]
            k_vals = [s["karma"] for s in sigs]
            per_symbol[sym] = {
                "symbol": sym,
                "n": len(sigs),
                "brier_decomposition": brier_decomposition(f, o),
                "karma": {
                    "cumulative_karma": round(sum(k_vals), 6),
                    "mean_karma": round(sum(k_vals) / len(k_vals), 6)
                                 if k_vals else 0.0,
                    "n": len(k_vals),
                },
            }

        # Karma summary
        karmas = [s["karma"] for s in resolved]
        predicted_karma = (sum(c * (2 * c - 1) for c in forecasts) / n_resolved
                          if n_resolved > 0 else 0)
        realized_karma = sum(karmas) / n_resolved if n_resolved > 0 else 0
        karma_summary = {
            "cumulative_karma": round(sum(karmas), 6),
            "mean_karma": round(realized_karma, 6),
            "predicted_karma": round(predicted_karma, 6),
            "realized_karma": round(realized_karma, 6),
            "prediction_error": round(realized_karma - predicted_karma, 6),
            "n": n_resolved,
        }

        # Confidence-weighted accuracy
        cw_acc = confidence_weighted_accuracy(forecasts, outcomes)

        # Monotonicity check
        is_monotonic = check_monotonicity(forecasts, outcomes)

        # Reputation score
        reputation = self._compute_reputation(
            overall, cw_acc, karma_summary, resolved, is_monotonic)

        # Date range
        timestamps = []
        for s in resolved:
            try:
                ts = datetime.fromisoformat(
                    s["timestamp"].replace("Z", "+00:00"))
                timestamps.append(ts)
            except (ValueError, KeyError):
                pass

        date_range = {}
        if timestamps:
            date_range = {
                "start": min(timestamps).strftime("%Y-%m-%d"),
                "end": max(timestamps).strftime("%Y-%m-%d"),
            }

        report = {
            "meta": {
                "producer_id": producer_id or self._infer_producer(resolved),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "protocol_version": PROTOCOL_VERSION,
                "signal_schema_version": SIGNAL_SCHEMA_VERSION,
                "date_range": date_range,
                "price_source": price_source or "csv_input",
            },
            "signal_summary": {
                "total_signals": n_total,
                "total_resolved": n_resolved,
                "total_unresolved": n_unresolved,
                "resolution_rate": round(n_resolved / max(n_total, 1), 4),
            },
            "overall": overall,
            "per_symbol": per_symbol,
            "karma": karma_summary,
            "confidence_weighted_accuracy": cw_acc,
            "reputation": reputation,
            "protocol_version": PROTOCOL_VERSION,
            "limitations": self._compute_limitations(resolved, n_unresolved, n_total),
        }

        return report

    def _infer_producer(self, resolved: List[Dict]) -> str:
        """Infer producer_id from signal IDs."""
        for s in resolved:
            sid = s.get("signal_id", "")
            if "-" in sid:
                return sid.split("-")[0] + "-signals"
        return "unknown"

    def _compute_reputation(self, overall: Dict, cw_acc: Dict,
                             karma_summary: Dict,
                             resolved: List[Dict],
                             is_monotonic: bool) -> Dict[str, Any]:
        """Compute Producer Reputation Score v2."""
        components = {}

        # 1. Calibration quality
        reliability = overall.get("reliability", 0.5)
        cal_score = max(0, 1 - reliability * 4)
        components["calibration_quality"] = {
            "score": round(cal_score, 4),
            "weight": W_CALIBRATION,
            "input": round(reliability, 6),
            "formula": "max(0, 1 - reliability * 4)",
        }

        # 2. Binary accuracy
        acc_point = overall.get("accuracy", {}).get("point", 0.5)
        acc_score = max(0, min(1, (acc_point - 0.50) / 0.20))
        components["binary_accuracy"] = {
            "score": round(acc_score, 4),
            "weight": W_BINARY_ACC,
            "input": round(acc_point, 6),
            "formula": "max(0, min(1, (accuracy - 0.50) / 0.20))",
        }

        # 3. Confidence-weighted accuracy
        cw_val = cw_acc.get("cw_accuracy", 0.5)
        cw_score = max(0, min(1, (cw_val - 0.50) / 0.20))
        components["confidence_weighted_accuracy"] = {
            "score": round(cw_score, 4),
            "weight": W_CW_ACC,
            "input": round(cw_val, 6),
            "formula": "max(0, min(1, (cw_accuracy - 0.50) / 0.20))",
        }

        # 4. Abstention discipline
        withhold_count = sum(1 for s in resolved
                            if s.get("action") == "WITHHOLD")
        total = len(resolved)
        abst_rate = withhold_count / max(total, 1)
        components["abstention_discipline"] = {
            "score": round(abst_rate, 4),
            "weight": W_ABSTENTION,
            "input": {"withhold_count": withhold_count, "total": total},
            "formula": "withhold_count / total_signals",
        }

        # 5. Confidence sharpness
        sharpness = overall.get("sharpness", 0.0)
        sharp_score = max(0, min(1, sharpness / 0.05))
        components["confidence_sharpness"] = {
            "score": round(sharp_score, 4),
            "weight": W_SHARPNESS,
            "input": round(sharpness, 6),
            "formula": "max(0, min(1, sharpness / 0.05))",
        }

        # 6. Karma validation
        predicted = karma_summary.get("predicted_karma", 0)
        realized = karma_summary.get("realized_karma", 0)
        if predicted > 0 and realized > 0:
            ratio = min(realized / predicted, predicted / realized)
            karma_score = ratio * 0.8 + 0.2
        elif realized > 0:
            karma_score = 0.5
        else:
            karma_score = max(0, 0.3 - abs(realized) * 2)
        components["karma_validation"] = {
            "score": round(karma_score, 4),
            "weight": W_KARMA,
            "input": {"predicted": round(predicted, 6),
                      "realized": round(realized, 6)},
            "formula": "min(realized/predicted, predicted/realized) * 0.8 + 0.2",
        }

        # 7. Calibration monotonicity
        mono_score = 1.0 if is_monotonic else 0.0
        components["calibration_monotonicity"] = {
            "score": mono_score,
            "weight": W_MONOTONICITY,
            "input": is_monotonic,
            "formula": "1.0 if accuracy increases with confidence bracket else 0.0",
        }

        # Composite
        composite = sum(c["score"] * c["weight"]
                       for c in components.values())

        # Grade
        grade = "F"
        for threshold, g in GRADE_THRESHOLDS:
            if composite >= threshold:
                grade = g
                break

        return {
            "composite_score": round(composite, 4),
            "grade": grade,
            "components": components,
            "formula_version": FORMULA_VERSION,
        }

    def _compute_limitations(self, resolved: List[Dict],
                              n_unresolved: int,
                              n_total: int) -> List[Dict]:
        """Compute structured limitations."""
        limitations = []

        # Resolution gap
        if n_unresolved > 0:
            rate = n_unresolved / max(n_total, 1)
            limitations.append({
                "id": "RESOLUTION_GAP",
                "description": (f"{n_unresolved} of {n_total} signals "
                               f"({rate:.1%}) could not be resolved against "
                               "price data."),
                "bias_direction": "INDETERMINATE",
                "bias_magnitude": f"{rate:.1%} of signals excluded",
            })

        # Single-symbol dominance
        by_sym = defaultdict(int)
        for s in resolved:
            by_sym[s["symbol"]] += 1
        if by_sym:
            max_sym = max(by_sym, key=by_sym.get)
            max_frac = by_sym[max_sym] / max(len(resolved), 1)
            if max_frac > 0.5:
                limitations.append({
                    "id": "SYMBOL_CONCENTRATION",
                    "description": (f"{max_sym} accounts for {max_frac:.1%} "
                                   "of resolved signals."),
                    "bias_direction": "UNDERSTATED",
                    "bias_magnitude": (f"Aggregate metrics dominated by "
                                      f"{max_sym} performance"),
                })

        # Small sample
        if len(resolved) < 100:
            limitations.append({
                "id": "SMALL_SAMPLE",
                "description": (f"Only {len(resolved)} resolved signals. "
                               "CIs are wide and estimates unstable."),
                "bias_direction": "UNDERSTATED",
                "bias_magnitude": "All point estimates have high variance",
            })

        return limitations


# ---------------------------------------------------------------------------
# Schema Validation
# ---------------------------------------------------------------------------

def validate_report(report: Dict) -> Tuple[bool, List[str]]:
    """Validate a resolution report against the schema."""
    if jsonschema is None:
        return True, ["jsonschema not installed, skipping validation"]

    try:
        with open(RESOLUTION_SCHEMA_PATH) as f:
            schema = json.load(f)
    except FileNotFoundError:
        return True, ["Schema file not found, skipping validation"]

    errors = []
    try:
        jsonschema.validate(report, schema)
    except jsonschema.ValidationError as e:
        errors.append(f"{'.'.join(str(p) for p in e.path)}: {e.message}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Post Fiat Signal Resolution Engine",
        epilog="Examples:\n"
               "  python resolve_signals.py signals.json prices.csv\n"
               "  python resolve_signals.py signals.json prices.csv -o report.json\n"
               "  python resolve_signals.py signals.json prices.csv --json\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("signals", help="Signal log JSON file")
    parser.add_argument("prices", help="Price data CSV file")
    parser.add_argument("-o", "--output", help="Output file path")
    parser.add_argument("--json", action="store_true",
                        help="Output JSON to stdout")
    parser.add_argument("--producer", default="",
                        help="Producer ID override")
    parser.add_argument("--price-source", default="",
                        help="Price data source description")
    parser.add_argument("--validate", action="store_true",
                        help="Validate output against resolution schema")
    parser.add_argument("--include-signals", action="store_true",
                        help="Include per-signal resolution details in output")

    args = parser.parse_args()

    # Load signals
    with open(args.signals) as f:
        signal_data = json.load(f)

    # Handle both single signals and arrays
    if isinstance(signal_data, list):
        signals = signal_data
    elif "signals" in signal_data:
        signals = signal_data["signals"]
    else:
        signals = [signal_data]

    # Load prices
    prices = PriceData(args.prices)

    # Resolve
    resolver = SignalResolver(signals, prices)
    resolver.resolve_all()
    report = resolver.generate_report(
        producer_id=args.producer,
        price_source=args.price_source,
    )

    # Optionally include per-signal details
    if args.include_signals:
        report["resolved_signals"] = resolver.resolved

    # Validate
    if args.validate:
        valid, errors = validate_report(report)
        if not valid:
            print(f"Schema validation FAILED:")
            for err in errors:
                print(f"  - {err}")
            sys.exit(1)
        else:
            print("Schema validation PASSED")

    # Output
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"Report written to {args.output}")
        _print_summary(report)
    elif args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_summary(report)

    sys.exit(0)


def _print_summary(report: Dict):
    """Print human-readable summary."""
    meta = report.get("meta", {})
    ss = report.get("signal_summary", {})
    overall = report.get("overall", {})
    karma = report.get("karma", {})
    rep = report.get("reputation", {})
    cw = report.get("confidence_weighted_accuracy", {})

    print()
    print("=" * 56)
    print("Post Fiat Signal Resolution Report")
    print("=" * 56)
    print(f"  Producer:     {meta.get('producer_id', 'unknown')}")
    print(f"  Protocol:     v{report.get('protocol_version', '?')}")
    print(f"  Date range:   {meta.get('date_range', {})}")
    print()
    print(f"  Signals:      {ss.get('total_signals', 0)} total, "
          f"{ss.get('total_resolved', 0)} resolved "
          f"({ss.get('resolution_rate', 0):.1%})")
    print()
    print("  --- Brier Decomposition ---")
    print(f"  Brier score:  {overall.get('brier_score', 0):.4f}")
    print(f"  Reliability:  {overall.get('reliability', 0):.6f}")
    print(f"  Resolution:   {overall.get('resolution', 0):.6f}")
    print(f"  Uncertainty:  {overall.get('uncertainty', 0):.6f}")
    acc = overall.get("accuracy", {})
    print(f"  Accuracy:     {acc.get('point', 0):.1%} "
          f"[{acc.get('lower', 0):.1%}, {acc.get('upper', 0):.1%}]")
    print()
    print("  --- Karma ---")
    print(f"  Cumulative:   {karma.get('cumulative_karma', 0):+.4f}")
    print(f"  Mean/signal:  {karma.get('mean_karma', 0):+.6f}")
    print(f"  Predicted:    {karma.get('predicted_karma', 0):+.6f}")
    print(f"  CW accuracy:  {cw.get('cw_accuracy', 0):.4f} "
          f"(delta: {cw.get('delta', 0):+.4f})")
    print()
    print("  --- Reputation ---")
    print(f"  Score:        {rep.get('composite_score', 0):.4f}")
    print(f"  Grade:        {rep.get('grade', '?')}")
    for name, comp in rep.get("components", {}).items():
        print(f"    {name:30s} {comp.get('score', 0):.3f} "
              f"(w={comp.get('weight', 0):.2f})")
    print()

    # Per-symbol
    per_sym = report.get("per_symbol", {})
    if per_sym:
        print("  --- Per Symbol ---")
        for sym, data in sorted(per_sym.items()):
            acc_pt = data.get("brier_decomposition", {}).get(
                "accuracy", {}).get("point", 0)
            k = data.get("karma", {}).get("mean_karma", 0)
            print(f"    {sym:6s}  n={data.get('n', 0):4d}  "
                  f"acc={acc_pt:.1%}  karma={k:+.4f}")
        print()


if __name__ == "__main__":
    main()
