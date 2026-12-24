"""Tests for market.analyzer.analyze_coin (network replaced by fixtures)."""

from urllib.error import HTTPError

import pytest

import market.analyzer as analyzer
from strategy.parameters import (
    DEFAULT_STRATEGY_PARAMETERS,
    StrategyParameters,
)


def _uptrend(n=250, growth=0.001, start=100.0):
    """Compounding rise that produces a genuine BUY setup."""
    values = [start]
    for _ in range(1, n):
        values.append(values[-1] * (1 + growth))
    return values


def test_supported_coin_returns_full_schema(monkeypatch):
    closes = _uptrend()
    volumes = [1_000_000.0] * len(closes)

    def fake_fetch(symbol):
        return closes, volumes

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)

    result = analyzer.analyze_coin("BTC")
    for key in ("symbol", "price", "trend", "signal", "confidence"):
        assert key in result
    assert result["symbol"] == "BTC"
    assert result["price"] == pytest.approx(closes[-1])
    assert result["trend"] == "Bullish"
    assert result["signal"] == "BUY"
    assert 0 <= result["confidence"] <= 100


def test_symbol_is_case_insensitive(monkeypatch):
    closes = _uptrend()

    def fake_fetch(symbol):
        return closes, [1_000_000.0] * len(closes)

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)
    assert analyzer.analyze_coin("eth")["symbol"] == "ETH"


def test_fetch_failure_returns_placeholder(monkeypatch):
    def fake_fetch(symbol):
        raise RuntimeError("CoinGecko unavailable")

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)

    result = analyzer.analyze_coin("BTC")
    assert result["price"] == "Unknown"
    assert result["trend"] == "Unknown"
    assert result["signal"] == "WAIT"
    assert result["confidence"] == 0


def test_analysis_rate_limit_returns_placeholder_without_retry(monkeypatch):
    calls = []

    def rate_limited(url, timeout=None):
        calls.append((url, timeout))
        raise HTTPError(url, 429, "Too Many Requests", None, None)

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", rate_limited)

    result = analyzer.analyze_coin("BTC")

    assert result["signal"] == "WAIT"
    assert result["confidence"] == 0
    assert len(calls) == 1
    assert calls[0][1] == 10


def test_current_price_rate_limit_returns_none_without_retry(monkeypatch):
    calls = []

    def rate_limited(url, timeout=None):
        calls.append((url, timeout))
        raise HTTPError(url, 429, "Too Many Requests", None, None)

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", rate_limited)

    assert analyzer.get_current_price("BTC") is None
    assert len(calls) == 1
    assert calls[0][1] == 10


def test_insufficient_candles_returns_placeholder(monkeypatch):
    def fake_fetch(symbol):
        return _uptrend(n=10), [1_000_000.0] * 10

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)

    result = analyzer.analyze_coin("BTC")
    assert result["price"] == "Unknown"
    assert result["trend"] == "Unknown"


def test_unsupported_coin_returns_placeholder_without_fetching(monkeypatch):
    def fake_fetch(symbol):
        raise AssertionError("fetch must not be called for unsupported coins")

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)

    result = analyzer.analyze_coin("XRP")
    assert result["symbol"] == "XRP"
    assert result["price"] == "Unknown"
    assert result["signal"] == "WAIT"


def test_parameters_are_forwarded_to_compute_analysis(monkeypatch):
    closes = _uptrend()
    monkeypatch.setattr(
        analyzer,
        "_fetch_market_chart",
        lambda symbol: (closes, [1_000_000.0] * len(closes)),
    )
    captured = {}

    def fake_compute(received_closes, volumes=None, *, parameters=None):
        captured["parameters"] = parameters
        return {
            "trend": "Bullish",
            "signal": "BUY",
            "confidence": 88,
            "indicators": None,
        }

    monkeypatch.setattr(analyzer, "compute_analysis", fake_compute)
    custom = StrategyParameters(min_candles=200)

    result = analyzer.analyze_coin("BTC", parameters=custom)

    assert captured["parameters"] is custom
    assert result["signal"] == "BUY"
    assert result["confidence"] == 88


def test_omitted_parameters_forward_the_default_instance(monkeypatch):
    closes = _uptrend()
    monkeypatch.setattr(
        analyzer,
        "_fetch_market_chart",
        lambda symbol: (closes, [1_000_000.0] * len(closes)),
    )
    captured = {}

    def fake_compute(received_closes, volumes=None, *, parameters=None):
        captured["parameters"] = parameters
        return {
            "trend": "Bullish",
            "signal": "WAIT",
            "confidence": 45,
            "indicators": None,
        }

    monkeypatch.setattr(analyzer, "compute_analysis", fake_compute)

    analyzer.analyze_coin("BTC")

    assert captured["parameters"] is DEFAULT_STRATEGY_PARAMETERS


@pytest.mark.parametrize(
    ("min_candles", "expected_price"),
    [(200, None), (300, "Unknown")],
)
def test_custom_min_candles_controls_insufficient_history(
    monkeypatch, min_candles, expected_price
):
    closes = _uptrend()  # 250 bars
    monkeypatch.setattr(
        analyzer,
        "_fetch_market_chart",
        lambda symbol: (closes, [1_000_000.0] * len(closes)),
    )

    result = analyzer.analyze_coin(
        "BTC",
        parameters=StrategyParameters(min_candles=min_candles),
    )

    if expected_price is None:
        assert result["price"] == pytest.approx(closes[-1])
        assert result["trend"] != "Unknown"
    else:
        assert result["price"] == expected_price
        assert result["trend"] == "Unknown"
        assert result["signal"] == "WAIT"


def test_omitted_parameters_preserve_existing_output(monkeypatch):
    closes = _uptrend()
    monkeypatch.setattr(
        analyzer,
        "_fetch_market_chart",
        lambda symbol: (closes, [1_000_000.0] * len(closes)),
    )

    omitted = analyzer.analyze_coin("BTC")
    explicit = analyzer.analyze_coin(
        "BTC",
        parameters=DEFAULT_STRATEGY_PARAMETERS,
    )

    assert omitted == explicit


def test_invalid_parameters_type_is_rejected(monkeypatch):
    def fake_fetch(symbol):
        raise AssertionError("fetch must not be called")

    monkeypatch.setattr(analyzer, "_fetch_market_chart", fake_fetch)

    with pytest.raises(TypeError, match="parameters"):
        analyzer.analyze_coin("BTC", parameters=object())
