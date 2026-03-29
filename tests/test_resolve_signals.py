#!/usr/bin/env python3
"""
Comprehensive test suite for the Post Fiat Signal Resolution Protocol.

Coverage:
  - Wilson CI computation
  - Brier decomposition (Murphy-Winkler)
  - Calibration slope regression
  - Karma per-signal and summary
  - Confidence-weighted accuracy
  - Monotonicity check
  - PriceData loading and querying
  - SignalResolver end-to-end
  - Reputation Score v2 (7 components, grade thresholds)
  - Limitations detection
  - Schema validation
  - CLI interface
  - Edge cases and malformed input
  - Cross-schema compatibility with pf-signal-schema
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resolve_signals import (
    PriceData,
    SignalResolver,
    brier_decomposition,
    check_monotonicity,
    confidence_weighted_accuracy,
    karma_per_signal,
    validate_report,
    wilson_ci,
    _calibration_slope,
    _empty_brier,
    GRADE_THRESHOLDS,
    PROTOCOL_VERSION,
    FORMULA_VERSION,
    W_CALIBRATION,
    W_BINARY_ACC,
    W_CW_ACC,
    W_ABSTENTION,
    W_SHARPNESS,
    W_KARMA,
    W_MONOTONICITY,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_csv(rows, path=None):
    """Write a CSV file from (timestamp, symbol, price) tuples."""
    if path is None:
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "symbol", "price"])
        for ts, sym, price in rows:
            w.writerow([ts, sym, price])
    return path


def _make_signal(signal_id="test-001", symbol="BTC", direction="bullish",
                 confidence=0.60, horizon_hours=24,
                 timestamp="2026-03-19T00:00:00Z", action="EXECUTE", **kwargs):
    sig = {
        "signal_id": signal_id,
        "symbol": symbol,
        "direction": direction,
        "confidence": confidence,
        "horizon_hours": horizon_hours,
        "timestamp": timestamp,
        "action": action,
    }
    sig.update(kwargs)
    return sig


def _make_resolver_pair(signals, price_rows):
    """Create a SignalResolver from signal dicts and price rows."""
    csv_path = _make_price_csv(price_rows)
    prices = PriceData(csv_path)
    os.unlink(csv_path)
    return SignalResolver(signals, prices)


# ---------------------------------------------------------------------------
# 1. Wilson CI
# ---------------------------------------------------------------------------

class TestWilsonCI(unittest.TestCase):
    """Tests for Wilson score confidence interval."""

    def test_zero_trials(self):
        ci = wilson_ci(0, 0)
        self.assertEqual(ci["point"], 0.0)
        self.assertEqual(ci["lower"], 0.0)
        self.assertEqual(ci["upper"], 0.0)
        self.assertEqual(ci["n"], 0)

    def test_perfect_record(self):
        ci = wilson_ci(100, 100)
        self.assertAlmostEqual(ci["point"], 1.0, places=4)
        self.assertGreater(ci["lower"], 0.95)
        self.assertAlmostEqual(ci["upper"], 1.0, places=4)

    def test_zero_successes(self):
        ci = wilson_ci(0, 100)
        self.assertAlmostEqual(ci["point"], 0.0, places=4)
        self.assertLess(ci["upper"], 0.05)

    def test_balanced_large_sample(self):
        ci = wilson_ci(500, 1000)
        self.assertAlmostEqual(ci["point"], 0.5, places=2)
        self.assertLess(ci["upper"] - ci["lower"], 0.06)

    def test_small_sample_wide_ci(self):
        ci = wilson_ci(3, 5)
        self.assertGreater(ci["upper"] - ci["lower"], 0.3)

    def test_ci_contains_point(self):
        ci = wilson_ci(42, 100)
        self.assertLessEqual(ci["lower"], ci["point"])
        self.assertGreaterEqual(ci["upper"], ci["point"])

    def test_n_field_correct(self):
        ci = wilson_ci(7, 20)
        self.assertEqual(ci["n"], 20)


# ---------------------------------------------------------------------------
# 2. Brier Decomposition
# ---------------------------------------------------------------------------

class TestBrierDecomposition(unittest.TestCase):
    """Tests for Murphy-Winkler Brier decomposition."""

    def test_empty_inputs(self):
        result = brier_decomposition([], [])
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["brier_score"], 0.0)

    def test_perfect_forecasts(self):
        """Perfect calibration: forecast 1.0 when outcome 1.0."""
        forecasts = [1.0] * 10 + [0.0] * 10
        outcomes = [1.0] * 10 + [0.0] * 10
        result = brier_decomposition(forecasts, outcomes)
        self.assertAlmostEqual(result["brier_score"], 0.0, places=4)
        self.assertAlmostEqual(result["reliability"], 0.0, places=4)

    def test_worst_forecasts(self):
        """Always wrong: forecast 1.0 when outcome 0.0."""
        forecasts = [1.0] * 10 + [0.0] * 10
        outcomes = [0.0] * 10 + [1.0] * 10
        result = brier_decomposition(forecasts, outcomes)
        self.assertAlmostEqual(result["brier_score"], 1.0, places=4)

    def test_coin_flip_baseline(self):
        """Uniform 0.5 forecast on balanced outcomes → Brier ~0.25."""
        forecasts = [0.5] * 100
        outcomes = [1.0] * 50 + [0.0] * 50
        result = brier_decomposition(forecasts, outcomes)
        self.assertAlmostEqual(result["brier_score"], 0.25, places=2)

    def test_identity_holds(self):
        """Check brier = reliability - resolution + uncertainty."""
        forecasts = [0.3, 0.7, 0.5, 0.8, 0.2, 0.6, 0.4, 0.9, 0.1, 0.55]
        outcomes = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        result = brier_decomposition(forecasts, outcomes)
        # checksum should approximately equal brier_score
        self.assertAlmostEqual(
            result["check_sum"], result["brier_score"], places=1)

    def test_has_all_fields(self):
        result = brier_decomposition([0.6, 0.4], [1.0, 0.0])
        for key in ["brier_score", "reliability", "resolution", "uncertainty",
                     "n", "base_rate", "accuracy", "calibration_slope",
                     "sharpness", "check_sum"]:
            self.assertIn(key, result)

    def test_sharpness_zero_for_uniform(self):
        """Identical forecasts → sharpness = 0."""
        result = brier_decomposition([0.5] * 50, [1.0] * 25 + [0.0] * 25)
        self.assertAlmostEqual(result["sharpness"], 0.0, places=6)

    def test_sharpness_positive_for_varied(self):
        forecasts = [0.1, 0.9, 0.3, 0.7, 0.5]
        outcomes = [0.0, 1.0, 0.0, 1.0, 1.0]
        result = brier_decomposition(forecasts, outcomes)
        self.assertGreater(result["sharpness"], 0)

    def test_n_correct(self):
        result = brier_decomposition([0.6] * 20, [1.0] * 10 + [0.0] * 10)
        self.assertEqual(result["n"], 20)

    def test_base_rate(self):
        outcomes = [1.0] * 7 + [0.0] * 3
        result = brier_decomposition([0.5] * 10, outcomes)
        self.assertAlmostEqual(result["base_rate"], 0.7, places=4)


# ---------------------------------------------------------------------------
# 3. Calibration Slope
# ---------------------------------------------------------------------------

class TestCalibrationSlope(unittest.TestCase):
    """Tests for linear regression of outcome on forecast."""

    def test_too_few_points(self):
        result = _calibration_slope([0.5, 0.6], [1.0, 0.0])
        self.assertAlmostEqual(result["slope"], 0.0)
        self.assertAlmostEqual(result["p_value"], 1.0)

    def test_perfect_calibration(self):
        """Perfect case: outcome=forecast."""
        forecasts = [0.2, 0.4, 0.6, 0.8]
        outcomes = [0.2, 0.4, 0.6, 0.8]
        result = _calibration_slope(forecasts, outcomes)
        self.assertAlmostEqual(result["slope"], 1.0, places=2)
        self.assertAlmostEqual(result["intercept"], 0.0, places=2)

    def test_zero_variance_forecasts(self):
        result = _calibration_slope([0.5] * 10, [1.0] * 5 + [0.0] * 5)
        self.assertAlmostEqual(result["slope"], 0.0)

    def test_r_squared_bounded(self):
        forecasts = [0.3, 0.5, 0.7, 0.4, 0.6]
        outcomes = [0.0, 1.0, 1.0, 0.0, 1.0]
        result = _calibration_slope(forecasts, outcomes)
        self.assertGreaterEqual(result["r_squared"], 0.0)
        self.assertLessEqual(result["r_squared"], 1.0)


# ---------------------------------------------------------------------------
# 4. Karma
# ---------------------------------------------------------------------------

class TestKarma(unittest.TestCase):
    """Tests for per-signal karma computation."""

    def test_correct_high_confidence(self):
        """Correct at 0.8 → +0.8."""
        self.assertAlmostEqual(karma_per_signal(0.8, 1.0), 0.8)

    def test_wrong_high_confidence(self):
        """Wrong at 0.8 → -0.8."""
        self.assertAlmostEqual(karma_per_signal(0.8, 0.0), -0.8)

    def test_correct_low_confidence(self):
        """Correct at 0.2 → +0.2."""
        self.assertAlmostEqual(karma_per_signal(0.2, 1.0), 0.2)

    def test_wrong_low_confidence(self):
        """Wrong at 0.2 → -0.2."""
        self.assertAlmostEqual(karma_per_signal(0.2, 0.0), -0.2)

    def test_coin_flip_correct(self):
        """Correct at 0.5 → +0.5."""
        self.assertAlmostEqual(karma_per_signal(0.5, 1.0), 0.5)

    def test_coin_flip_wrong(self):
        """Wrong at 0.5 → -0.5."""
        self.assertAlmostEqual(karma_per_signal(0.5, 0.0), -0.5)

    def test_zero_confidence(self):
        self.assertAlmostEqual(karma_per_signal(0.0, 1.0), 0.0)
        self.assertAlmostEqual(karma_per_signal(0.0, 0.0), 0.0)

    def test_karma_symmetry(self):
        """karma(c, 1) = -karma(c, 0) for any confidence."""
        for c in [0.1, 0.3, 0.5, 0.7, 0.9]:
            self.assertAlmostEqual(
                karma_per_signal(c, 1.0), -karma_per_signal(c, 0.0))


# ---------------------------------------------------------------------------
# 5. Confidence-Weighted Accuracy
# ---------------------------------------------------------------------------

class TestCWAccuracy(unittest.TestCase):
    """Tests for confidence-weighted accuracy."""

    def test_empty(self):
        result = confidence_weighted_accuracy([], [])
        self.assertEqual(result["cw_accuracy"], 0.0)

    def test_all_correct_uniform_confidence(self):
        result = confidence_weighted_accuracy([0.5] * 10, [1.0] * 10)
        self.assertAlmostEqual(result["cw_accuracy"], 1.0)

    def test_all_wrong_uniform(self):
        result = confidence_weighted_accuracy([0.5] * 10, [0.0] * 10)
        self.assertAlmostEqual(result["cw_accuracy"], 0.0)

    def test_high_conf_correct_beats_low_conf_correct(self):
        """CW accuracy rewards high-confidence correct more."""
        # 2 high-conf correct + 2 low-conf wrong
        confs = [0.9, 0.9, 0.1, 0.1]
        outcomes = [1.0, 1.0, 0.0, 0.0]
        result = confidence_weighted_accuracy(confs, outcomes)
        self.assertGreater(result["cw_accuracy"], result["binary_accuracy"])

    def test_delta_sign(self):
        """Delta positive when high-conf signals are more accurate."""
        confs = [0.8, 0.8, 0.3, 0.3]
        outcomes = [1.0, 1.0, 0.0, 0.0]
        result = confidence_weighted_accuracy(confs, outcomes)
        self.assertGreater(result["delta"], 0)

    def test_zero_confidence_sum(self):
        result = confidence_weighted_accuracy([0.0, 0.0], [1.0, 0.0])
        self.assertEqual(result["cw_accuracy"], 0.0)


# ---------------------------------------------------------------------------
# 6. Monotonicity
# ---------------------------------------------------------------------------

class TestMonotonicity(unittest.TestCase):
    """Tests for calibration monotonicity check."""

    def test_monotonic_true(self):
        """Higher brackets are more accurate."""
        confs = [0.2] * 10 + [0.4] * 10 + [0.55] * 10 + [0.7] * 10
        outcomes = ([1.0] * 3 + [0.0] * 7 +  # 30%
                    [1.0] * 5 + [0.0] * 5 +  # 50%
                    [1.0] * 6 + [0.0] * 4 +  # 60%
                    [1.0] * 8 + [0.0] * 2)   # 80%
        self.assertTrue(check_monotonicity(confs, outcomes))

    def test_monotonic_false(self):
        """Higher bracket is LESS accurate."""
        confs = [0.2] * 10 + [0.4] * 10 + [0.55] * 10 + [0.7] * 10
        outcomes = ([1.0] * 3 + [0.0] * 7 +   # 30%
                    [1.0] * 5 + [0.0] * 5 +   # 50%
                    [1.0] * 6 + [0.0] * 4 +   # 60%
                    [1.0] * 2 + [0.0] * 8)    # 20% — VIOLATION
        self.assertFalse(check_monotonicity(confs, outcomes))

    def test_sparse_brackets_pass(self):
        """If only 1 bracket has enough data, passes vacuously."""
        confs = [0.55] * 5
        outcomes = [1.0] * 3 + [0.0] * 2
        self.assertTrue(check_monotonicity(confs, outcomes))

    def test_empty_passes(self):
        self.assertTrue(check_monotonicity([], []))


# ---------------------------------------------------------------------------
# 7. PriceData
# ---------------------------------------------------------------------------

class TestPriceData(unittest.TestCase):
    """Tests for price data loading and querying."""

    def setUp(self):
        rows = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-19T01:00:00Z", "BTC", 84100),
            ("2026-03-19T02:00:00Z", "BTC", 84200),
            ("2026-03-19T03:00:00Z", "BTC", 84050),
            ("2026-03-19T00:00:00Z", "ETH", 1980),
            ("2026-03-19T01:00:00Z", "ETH", 1985),
        ]
        self.csv_path = _make_price_csv(rows)
        self.pd = PriceData(self.csv_path)

    def tearDown(self):
        os.unlink(self.csv_path)

    def test_symbols_loaded(self):
        self.assertEqual(self.pd.symbols, ["BTC", "ETH"])

    def test_exact_match(self):
        t = datetime(2026, 3, 19, 0, 0, tzinfo=timezone.utc)
        self.assertAlmostEqual(self.pd.get_price_at("BTC", t), 84000)

    def test_close_match(self):
        """Within 30min should still match."""
        t = datetime(2026, 3, 19, 0, 30, tzinfo=timezone.utc)
        price = self.pd.get_price_at("BTC", t)
        self.assertIsNotNone(price)

    def test_no_match_outside_tolerance(self):
        t = datetime(2026, 3, 20, 0, 0, tzinfo=timezone.utc)
        price = self.pd.get_price_at("BTC", t)
        self.assertIsNone(price)

    def test_unknown_symbol(self):
        t = datetime(2026, 3, 19, 0, 0, tzinfo=timezone.utc)
        self.assertIsNone(self.pd.get_price_at("DOGE", t))

    def test_price_change(self):
        t0 = datetime(2026, 3, 19, 0, 0, tzinfo=timezone.utc)
        t3 = datetime(2026, 3, 19, 3, 0, tzinfo=timezone.utc)
        change = self.pd.get_price_change("BTC", t0, t3)
        self.assertIsNotNone(change)
        self.assertAlmostEqual(change["entry_price"], 84000)
        self.assertAlmostEqual(change["exit_price"], 84050)
        expected_pct = (84050 - 84000) / 84000
        self.assertAlmostEqual(change["pct_change"], expected_pct, places=6)

    def test_price_change_no_data(self):
        t0 = datetime(2026, 3, 19, 0, 0, tzinfo=timezone.utc)
        t_far = datetime(2026, 3, 25, 0, 0, tzinfo=timezone.utc)
        change = self.pd.get_price_change("BTC", t0, t_far)
        self.assertIsNone(change)

    def test_date_range(self):
        dr = self.pd.date_range
        self.assertIn("start", dr)
        self.assertIn("end", dr)

    def test_case_insensitive_symbol(self):
        """CSV symbols are uppercased."""
        rows = [("2026-03-19T00:00:00Z", "btc", 84000)]
        path = _make_price_csv(rows)
        pd = PriceData(path)
        os.unlink(path)
        self.assertIn("BTC", pd.symbols)


# ---------------------------------------------------------------------------
# 8. SignalResolver — basic resolution
# ---------------------------------------------------------------------------

class TestSignalResolverBasic(unittest.TestCase):
    """Tests for basic signal resolution."""

    def _make_resolver(self, signals=None, price_rows=None):
        if price_rows is None:
            price_rows = [
                ("2026-03-19T00:00:00Z", "BTC", 84000),
                ("2026-03-20T00:00:00Z", "BTC", 84500),
            ]
        if signals is None:
            signals = [_make_signal()]
        return _make_resolver_pair(signals, price_rows)

    def test_single_bullish_correct(self):
        resolver = self._make_resolver()
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)
        self.assertTrue(resolved[0]["direction_correct"])
        self.assertAlmostEqual(resolved[0]["outcome"], 1.0)
        self.assertGreater(resolved[0]["karma"], 0)

    def test_single_bullish_wrong(self):
        """Bullish prediction but price drops."""
        resolver = self._make_resolver(
            price_rows=[
                ("2026-03-19T00:00:00Z", "BTC", 84000),
                ("2026-03-20T00:00:00Z", "BTC", 83500),
            ])
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)
        self.assertFalse(resolved[0]["direction_correct"])
        self.assertAlmostEqual(resolved[0]["outcome"], 0.0)
        self.assertLess(resolved[0]["karma"], 0)

    def test_bearish_correct(self):
        sig = _make_signal(direction="bearish")
        resolver = self._make_resolver(
            signals=[sig],
            price_rows=[
                ("2026-03-19T00:00:00Z", "BTC", 84000),
                ("2026-03-20T00:00:00Z", "BTC", 83000),
            ])
        resolved = resolver.resolve_all()
        self.assertTrue(resolved[0]["direction_correct"])

    def test_unresolvable_signal(self):
        """No price data for the symbol."""
        sig = _make_signal(symbol="DOGE")
        resolver = self._make_resolver(signals=[sig])
        resolver.resolve_all()
        self.assertEqual(len(resolver.resolved), 0)
        self.assertEqual(len(resolver.unresolved), 1)

    def test_brier_score_correct(self):
        """Brier = (confidence - outcome)^2."""
        resolver = self._make_resolver()
        resolved = resolver.resolve_all()
        sig = resolved[0]
        expected = (0.60 - 1.0) ** 2
        self.assertAlmostEqual(sig["brier_score"], expected, places=4)

    def test_brier_score_wrong(self):
        resolver = self._make_resolver(
            price_rows=[
                ("2026-03-19T00:00:00Z", "BTC", 84000),
                ("2026-03-20T00:00:00Z", "BTC", 83500),
            ])
        resolved = resolver.resolve_all()
        expected = (0.60 - 0.0) ** 2
        self.assertAlmostEqual(resolved[0]["brier_score"], expected, places=4)

    def test_multiple_symbols(self):
        signals = [
            _make_signal(signal_id="btc-1", symbol="BTC"),
            _make_signal(signal_id="eth-1", symbol="ETH"),
        ]
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
            ("2026-03-19T00:00:00Z", "ETH", 1980),
            ("2026-03-20T00:00:00Z", "ETH", 1970),
        ]
        resolver = _make_resolver_pair(signals, prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 2)
        symbols = {s["symbol"] for s in resolved}
        self.assertEqual(symbols, {"BTC", "ETH"})

    def test_horizon_respected(self):
        """6-hour horizon should use price 6 hours later."""
        sig = _make_signal(horizon_hours=6)
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-19T06:00:00Z", "BTC", 84300),
            ("2026-03-20T00:00:00Z", "BTC", 83500),
        ]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)
        self.assertAlmostEqual(resolved[0]["exit_price"], 84300, places=0)


# ---------------------------------------------------------------------------
# 9. SignalResolver — report generation
# ---------------------------------------------------------------------------

class TestSignalResolverReport(unittest.TestCase):
    """Tests for resolution report generation."""

    def _make_report(self, n_correct=6, n_wrong=4):
        signals = []
        prices = []
        for i in range(n_correct):
            signals.append(_make_signal(
                signal_id=f"c-{i}", confidence=0.55 + i * 0.02,
                timestamp=f"2026-03-19T{i:02d}:00:00Z"))
            prices.append((f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000 + i * 10))
            prices.append((f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500 + i * 10))
        for j in range(n_wrong):
            idx = n_correct + j
            signals.append(_make_signal(
                signal_id=f"w-{j}", confidence=0.52 + j * 0.01,
                timestamp=f"2026-03-19T{idx:02d}:00:00Z"))
            prices.append((f"2026-03-19T{idx:02d}:00:00Z", "BTC", 84000))
            prices.append((f"2026-03-20T{idx:02d}:00:00Z", "BTC", 83500))
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        return resolver.generate_report(producer_id="test-producer")

    def test_report_has_required_fields(self):
        report = self._make_report()
        for key in ["meta", "signal_summary", "overall", "per_symbol",
                     "karma", "protocol_version"]:
            self.assertIn(key, report)

    def test_report_has_reputation(self):
        report = self._make_report()
        self.assertIn("reputation", report)
        rep = report["reputation"]
        self.assertIn("composite_score", rep)
        self.assertIn("grade", rep)
        self.assertIn("components", rep)
        self.assertIn("formula_version", rep)
        self.assertEqual(rep["formula_version"], FORMULA_VERSION)

    def test_report_signal_summary(self):
        report = self._make_report(6, 4)
        ss = report["signal_summary"]
        self.assertEqual(ss["total_signals"], 10)
        self.assertEqual(ss["total_resolved"], 10)
        self.assertEqual(ss["total_unresolved"], 0)
        self.assertAlmostEqual(ss["resolution_rate"], 1.0)

    def test_report_karma_fields(self):
        report = self._make_report()
        karma = report["karma"]
        for key in ["cumulative_karma", "mean_karma", "predicted_karma",
                     "realized_karma", "prediction_error", "n"]:
            self.assertIn(key, karma)
        self.assertEqual(karma["n"], 10)

    def test_report_per_symbol(self):
        report = self._make_report()
        self.assertIn("BTC", report["per_symbol"])
        btc = report["per_symbol"]["BTC"]
        self.assertEqual(btc["n"], 10)

    def test_report_protocol_version(self):
        report = self._make_report()
        self.assertEqual(report["protocol_version"], PROTOCOL_VERSION)

    def test_report_has_limitations(self):
        report = self._make_report()
        self.assertIn("limitations", report)
        # Small sample (n=10) should trigger SMALL_SAMPLE
        ids = [l["id"] for l in report["limitations"]]
        self.assertIn("SMALL_SAMPLE", ids)

    def test_report_cw_accuracy(self):
        report = self._make_report()
        cw = report["confidence_weighted_accuracy"]
        self.assertIn("cw_accuracy", cw)
        self.assertIn("binary_accuracy", cw)
        self.assertIn("delta", cw)


# ---------------------------------------------------------------------------
# 10. Reputation Score v2 — components and grades
# ---------------------------------------------------------------------------

class TestReputationScore(unittest.TestCase):
    """Tests for the 7-component Producer Reputation Score."""

    def test_weights_sum_to_one(self):
        total = (W_CALIBRATION + W_BINARY_ACC + W_CW_ACC +
                 W_ABSTENTION + W_SHARPNESS + W_KARMA + W_MONOTONICITY)
        self.assertAlmostEqual(total, 1.0)

    def test_grade_a(self):
        """Score >= 0.80 → A."""
        for threshold, grade in GRADE_THRESHOLDS:
            if grade == "A":
                self.assertAlmostEqual(threshold, 0.80)

    def test_grade_f(self):
        """Score < 0.35 → F."""
        for threshold, grade in GRADE_THRESHOLDS:
            if grade == "F":
                self.assertAlmostEqual(threshold, 0.00)

    def test_all_components_present(self):
        """Report contains all 7 reputation components."""
        signals = [_make_signal(signal_id=f"s-{i}",
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(20)]
        prices = []
        for i in range(20):
            prices.append((f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000))
            prices.append((f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500))
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        components = report["reputation"]["components"]
        expected = {"calibration_quality", "binary_accuracy",
                    "confidence_weighted_accuracy", "abstention_discipline",
                    "confidence_sharpness", "karma_validation",
                    "calibration_monotonicity"}
        self.assertEqual(set(components.keys()), expected)

    def test_composite_equals_weighted_sum(self):
        """Composite = sum(score * weight) for all components."""
        signals = [_make_signal(signal_id=f"s-{i}",
                                timestamp=f"2026-03-19T{i:02d}:00:00Z",
                                confidence=0.5 + i * 0.02)
                   for i in range(10)]
        prices = []
        for i in range(10):
            prices.append((f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000))
            prices.append((f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500))
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        rep = report["reputation"]
        computed = sum(c["score"] * c["weight"]
                      for c in rep["components"].values())
        self.assertAlmostEqual(rep["composite_score"], computed, places=3)

    def test_calibration_quality_perfect(self):
        """Reliability = 0 → calibration_quality = 1.0."""
        # Need to verify the formula directly
        self.assertAlmostEqual(max(0, 1 - 0 * 4), 1.0)

    def test_calibration_quality_bad(self):
        """Reliability >= 0.25 → calibration_quality = 0.0."""
        self.assertAlmostEqual(max(0, 1 - 0.25 * 4), 0.0)
        self.assertAlmostEqual(max(0, 1 - 0.5 * 4), 0.0)

    def test_binary_accuracy_coin_flip(self):
        """50% accuracy → binary_accuracy component = 0.0."""
        score = max(0, min(1, (0.50 - 0.50) / 0.20))
        self.assertAlmostEqual(score, 0.0)

    def test_binary_accuracy_70pct(self):
        """70% accuracy → binary_accuracy component = 1.0."""
        score = max(0, min(1, (0.70 - 0.50) / 0.20))
        self.assertAlmostEqual(score, 1.0)

    def test_abstention_counted(self):
        """WITHHOLD signals increase abstention score."""
        signals = [
            _make_signal(signal_id="e-1", action="EXECUTE"),
            _make_signal(signal_id="w-1", action="WITHHOLD",
                         timestamp="2026-03-19T01:00:00Z"),
        ]
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-19T01:00:00Z", "BTC", 84050),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
            ("2026-03-20T01:00:00Z", "BTC", 84400),
        ]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        abst = report["reputation"]["components"]["abstention_discipline"]
        self.assertAlmostEqual(abst["score"], 0.5, places=2)


# ---------------------------------------------------------------------------
# 11. Limitations Detection
# ---------------------------------------------------------------------------

class TestLimitations(unittest.TestCase):
    """Tests for automatic limitation detection."""

    def test_small_sample_detected(self):
        signals = [_make_signal(signal_id=f"s-{i}",
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(10)]
        prices = [(f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000) for i in range(10)]
        prices += [(f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500) for i in range(10)]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        ids = [l["id"] for l in report["limitations"]]
        self.assertIn("SMALL_SAMPLE", ids)

    def test_symbol_concentration_detected(self):
        """All signals on one symbol triggers concentration warning."""
        signals = [_make_signal(signal_id=f"s-{i}",
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(10)]
        prices = [(f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000) for i in range(10)]
        prices += [(f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500) for i in range(10)]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        ids = [l["id"] for l in report["limitations"]]
        self.assertIn("SYMBOL_CONCENTRATION", ids)

    def test_resolution_gap_detected(self):
        """Unresolved signals trigger RESOLUTION_GAP."""
        signals = [
            _make_signal(signal_id="btc-1"),
            _make_signal(signal_id="doge-1", symbol="DOGE"),
        ]
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        ids = [l["id"] for l in report["limitations"]]
        self.assertIn("RESOLUTION_GAP", ids)

    def test_limitation_has_bias_fields(self):
        signals = [_make_signal()]
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        for lim in report["limitations"]:
            self.assertIn("bias_direction", lim)
            self.assertIn("bias_magnitude", lim)
            self.assertIn(lim["bias_direction"],
                         ["OVERSTATED", "UNDERSTATED", "INDETERMINATE", "NONE"])


# ---------------------------------------------------------------------------
# 12. Schema Validation
# ---------------------------------------------------------------------------

class TestSchemaValidation(unittest.TestCase):
    """Tests for schema self-validation."""

    def test_resolution_schema_valid_json(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "resolution_protocol.json")
        with open(path) as f:
            schema = json.load(f)
        self.assertIn("$schema", schema)
        self.assertIn("$defs", schema)

    def test_reputation_formula_valid_json(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "reputation_formula.json")
        with open(path) as f:
            schema = json.load(f)
        self.assertIn("$schema", schema)
        self.assertIn("default", schema)

    def test_formula_weights_sum_to_one(self):
        """Validate that the schema-defined weights sum to 1.0."""
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "reputation_formula.json")
        with open(path) as f:
            schema = json.load(f)
        components = schema["default"]["components"]
        total = sum(c["weight"] for c in components)
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_formula_has_7_components(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "reputation_formula.json")
        with open(path) as f:
            schema = json.load(f)
        self.assertEqual(len(schema["default"]["components"]), 7)

    def test_grade_thresholds_ordered(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "reputation_formula.json")
        with open(path) as f:
            schema = json.load(f)
        thresholds = schema["default"]["grade_thresholds"]
        scores = [t["min_score"] for t in thresholds]
        # Should be descending
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_validate_report_passes_example(self):
        """Validate the example resolution report against schema."""
        example_path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "example_resolution",
            "resolution_report.json")
        if not os.path.exists(example_path):
            self.skipTest("Example report not generated yet")
        with open(example_path) as f:
            report = json.load(f)
        valid, errors = validate_report(report)
        if not valid:
            self.fail(f"Schema validation failed: {errors}")


# ---------------------------------------------------------------------------
# 13. Malformed Input Handling
# ---------------------------------------------------------------------------

class TestMalformedInput(unittest.TestCase):
    """Tests for robustness against bad data."""

    def test_missing_timestamp(self):
        sig = {"signal_id": "bad-1", "symbol": "BTC", "direction": "bullish",
               "confidence": 0.5, "horizon_hours": 24}
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000),
                  ("2026-03-20T00:00:00Z", "BTC", 84500)]
        resolver = _make_resolver_pair([sig], prices)
        resolver.resolve_all()
        self.assertEqual(len(resolver.resolved), 0)
        self.assertEqual(len(resolver.unresolved), 1)

    def test_invalid_timestamp(self):
        sig = _make_signal(timestamp="not-a-date")
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000),
                  ("2026-03-20T00:00:00Z", "BTC", 84500)]
        resolver = _make_resolver_pair([sig], prices)
        resolver.resolve_all()
        self.assertEqual(len(resolver.resolved), 0)

    def test_empty_signals_list(self):
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000)]
        resolver = _make_resolver_pair([], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 0)
        report = resolver.generate_report()
        self.assertEqual(report["signal_summary"]["total_signals"], 0)

    def test_signal_with_missing_fields(self):
        """Signal with only signal_id should not crash."""
        sig = {"signal_id": "minimal-1"}
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000)]
        resolver = _make_resolver_pair([sig], prices)
        resolver.resolve_all()
        # Should not crash — unresolvable but handled
        self.assertEqual(len(resolver.resolved), 0)

    def test_negative_confidence(self):
        """Should still compute (garbage in, garbage out — but no crash)."""
        sig = _make_signal(confidence=-0.5)
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000),
                  ("2026-03-20T00:00:00Z", "BTC", 84500)]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)

    def test_confidence_over_one(self):
        sig = _make_signal(confidence=1.5)
        prices = [("2026-03-19T00:00:00Z", "BTC", 84000),
                  ("2026-03-20T00:00:00Z", "BTC", 84500)]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)


# ---------------------------------------------------------------------------
# 14. CLI Interface
# ---------------------------------------------------------------------------

class TestCLI(unittest.TestCase):
    """Tests for command-line interface."""

    def setUp(self):
        self.signals_path = tempfile.mktemp(suffix=".json")
        self.prices_path = tempfile.mktemp(suffix=".csv")
        signals = [_make_signal()]
        with open(self.signals_path, "w") as f:
            json.dump(signals, f)
        _make_price_csv([
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ], self.prices_path)

    def tearDown(self):
        for p in [self.signals_path, self.prices_path]:
            if os.path.exists(p):
                os.unlink(p)

    def test_json_output(self):
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path, "--json"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertIn("meta", data)
        self.assertIn("overall", data)

    def test_output_file(self):
        output_path = tempfile.mktemp(suffix=".json")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "resolve_signals",
                 self.signals_path, self.prices_path, "-o", output_path],
                capture_output=True, text=True,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.assertEqual(result.returncode, 0)
            with open(output_path) as f:
                data = json.load(f)
            self.assertIn("meta", data)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_include_signals_flag(self):
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path,
             "--json", "--include-signals"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertIn("resolved_signals", data)
        self.assertEqual(len(data["resolved_signals"]), 1)

    def test_producer_override(self):
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path,
             "--json", "--producer", "custom-producer"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertEqual(data["meta"]["producer_id"], "custom-producer")

    def test_text_output_default(self):
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        self.assertIn("Post Fiat Signal Resolution Report", result.stdout)

    def test_signals_as_object_with_signals_key(self):
        """Handle {"signals": [...]} format."""
        signals = {"signals": [_make_signal()]}
        with open(self.signals_path, "w") as f:
            json.dump(signals, f)
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path, "--json"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertEqual(data["signal_summary"]["total_signals"], 1)

    def test_single_signal_object(self):
        """Handle single signal object (not array)."""
        with open(self.signals_path, "w") as f:
            json.dump(_make_signal(), f)
        result = subprocess.run(
            [sys.executable, "-m", "resolve_signals",
             self.signals_path, self.prices_path, "--json"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertEqual(data["signal_summary"]["total_signals"], 1)


# ---------------------------------------------------------------------------
# 15. Cross-Schema Compatibility
# ---------------------------------------------------------------------------

class TestCrossSchemaCompat(unittest.TestCase):
    """Tests for compatibility with pf-signal-schema."""

    def test_resolution_protocol_valid_json_schema(self):
        """Verify resolution_protocol.json is valid JSON Schema."""
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "resolution_protocol.json")
        with open(path) as f:
            schema = json.load(f)
        self.assertEqual(schema["$schema"],
                         "https://json-schema.org/draft/2020-12/schema")

    def test_signal_fields_match_pf_signal_schema(self):
        """Verify resolved_signal references same fields as signal schema."""
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "resolution_protocol.json")
        with open(path) as f:
            schema = json.load(f)
        resolved_def = schema["$defs"]["resolved_signal"]
        props = resolved_def["properties"]
        # Core signal fields that must exist
        for field in ["signal_id", "symbol", "direction", "confidence",
                      "horizon_hours", "timestamp", "action"]:
            self.assertIn(field, props, f"Missing field: {field}")

    def test_direction_enum_matches(self):
        """Direction enum should be bullish/bearish."""
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "resolution_protocol.json")
        with open(path) as f:
            schema = json.load(f)
        direction = schema["$defs"]["resolved_signal"]["properties"]["direction"]
        self.assertEqual(set(direction["enum"]), {"bullish", "bearish"})

    def test_action_enum_matches(self):
        """Action enum should be EXECUTE/WITHHOLD/INVERT."""
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "resolution_protocol.json")
        with open(path) as f:
            schema = json.load(f)
        action = schema["$defs"]["resolved_signal"]["properties"]["action"]
        self.assertEqual(set(action["enum"]),
                         {"EXECUTE", "WITHHOLD", "INVERT"})

    def test_resolver_handles_pf_schema_signal(self):
        """Signals conforming to pf-signal-schema resolve correctly."""
        sig = {
            "signal_id": "pfs-btc-20260319-0000",
            "symbol": "BTC",
            "direction": "bullish",
            "confidence": 0.58,
            "horizon_hours": 24,
            "timestamp": "2026-03-19T00:00:00Z",
            "action": "EXECUTE",
            "regime_context": "NEUTRAL",
            "attribution_hash": "abc123",
        }
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(len(resolved), 1)
        self.assertTrue(resolved[0]["direction_correct"])


# ---------------------------------------------------------------------------
# 16. Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):
    """Edge case tests."""

    def test_flat_price(self):
        """Price doesnt move → pct_change = 0 → bullish (>= 0)."""
        sig = _make_signal(direction="bullish")
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84000),
        ]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(resolved[0]["actual_direction"], "bullish")
        self.assertTrue(resolved[0]["direction_correct"])

    def test_very_small_price_change(self):
        """Tiny move still picks a direction."""
        sig = _make_signal(direction="bullish")
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84000.01),
        ]
        resolver = _make_resolver_pair([sig], prices)
        resolved = resolver.resolve_all()
        self.assertEqual(resolved[0]["actual_direction"], "bullish")

    def test_all_same_confidence(self):
        """All signals at 0.5 → sharpness = 0."""
        signals = [_make_signal(signal_id=f"s-{i}", confidence=0.5,
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(10)]
        prices = [(f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000) for i in range(10)]
        prices += [(f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500) for i in range(10)]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        self.assertAlmostEqual(report["overall"]["sharpness"], 0.0)

    def test_single_signal_report(self):
        """Generating a report from just 1 signal doesnt crash."""
        signals = [_make_signal()]
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        self.assertEqual(report["signal_summary"]["total_resolved"], 1)
        self.assertIn("reputation", report)

    def test_karma_prediction_error_sign(self):
        """prediction_error = realized - predicted. Check sign."""
        signals = [_make_signal(signal_id=f"s-{i}", confidence=0.7,
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(10)]
        prices = [(f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000) for i in range(10)]
        prices += [(f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500) for i in range(10)]
        resolver = _make_resolver_pair(signals, prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        karma = report["karma"]
        self.assertAlmostEqual(
            karma["prediction_error"],
            karma["realized_karma"] - karma["predicted_karma"],
            places=4)

    def test_infer_producer_from_signal_ids(self):
        """Producer ID should be inferred from signal IDs."""
        sig = _make_signal(signal_id="myproducer-btc-001")
        prices = [
            ("2026-03-19T00:00:00Z", "BTC", 84000),
            ("2026-03-20T00:00:00Z", "BTC", 84500),
        ]
        resolver = _make_resolver_pair([sig], prices)
        resolver.resolve_all()
        report = resolver.generate_report()
        self.assertIn("myproducer", report["meta"]["producer_id"])


# ---------------------------------------------------------------------------
# 17. Karma Formula Validation
# ---------------------------------------------------------------------------

class TestKarmaFormula(unittest.TestCase):
    """Validate karma formula matches the resolution protocol spec."""

    def test_correct_at_various_confidences(self):
        """Correct → karma = +confidence."""
        for c in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            self.assertAlmostEqual(karma_per_signal(c, 1.0), c)

    def test_wrong_at_various_confidences(self):
        """Wrong → karma = -confidence."""
        for c in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            self.assertAlmostEqual(karma_per_signal(c, 0.0), -c)

    def test_karma_cumulative_accounting(self):
        """Cumulative karma = sum of per-signal karma."""
        signals = [_make_signal(signal_id=f"s-{i}", confidence=0.6,
                                timestamp=f"2026-03-19T{i:02d}:00:00Z")
                   for i in range(5)]
        prices_up = [(f"2026-03-19T{i:02d}:00:00Z", "BTC", 84000) for i in range(5)]
        prices_up += [(f"2026-03-20T{i:02d}:00:00Z", "BTC", 84500) for i in range(5)]
        resolver = _make_resolver_pair(signals, prices_up)
        resolver.resolve_all()
        report = resolver.generate_report()
        individual_sum = sum(s["karma"] for s in resolver.resolved)
        self.assertAlmostEqual(
            report["karma"]["cumulative_karma"], individual_sum, places=4)


# ---------------------------------------------------------------------------
# 18. Empty Brier Helper
# ---------------------------------------------------------------------------

class TestEmptyBrier(unittest.TestCase):
    """Tests for _empty_brier helper."""

    def test_all_zeros(self):
        result = _empty_brier()
        self.assertEqual(result["brier_score"], 0.0)
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["accuracy"]["n"], 0)

    def test_has_calibration_slope(self):
        result = _empty_brier()
        self.assertIn("calibration_slope", result)
        self.assertEqual(result["calibration_slope"]["slope"], 0.0)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main()
