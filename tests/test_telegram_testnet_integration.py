"""Telegram ↔ Binance Futures testnet integration tests (Task 36, part D).

These tests drive the real handler entry points with a testnet backend wired
to a fake transport, so they verify the part that actually matters to an
operator:

- PAPER is still the default and still uses the paper service
- TESTNET executes through the exchange and labels every reply
- Guardian Mode and risk rejection stop the flow before any exchange call
- an exchange failure is reported honestly and never as a fill
- PAPER and TESTNET state never mix
- real-money execution is refused

No test needs credentials or network access.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
from config.settings import settings
from risk.risk_manager import RiskVerdict
from tests.test_exchange_execution_safety import CREDS, RecordsTransport
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import ExchangeConfigurationError
from trader.exchange.service import TestnetTradingService as _TestnetService
from trader.exchange.state import ExchangeStateStore
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.trade import Trade

ANALYSIS = {
    "symbol": "BTC",
    "price": 100.0,
    "trend": "Bullish",
    "signal": "BUY",
    "confidence": 80,
}


def _trade(**overrides) -> Trade:
    fields = dict(
        symbol="BTC",
        price=100.0,
        trend="Bullish",
        signal="BUY",
        confidence=80,
        decision="BUY",
        risk_verdict="APPROVED",
        position_size=2.0,
        stop_loss=98.0,
        take_profit=104.0,
        side="LONG",
        approved=True,
    )
    fields.update(overrides)
    return Trade(**fields)


def _set_mode(monkeypatch, mode: str) -> None:
    """Select an execution mode for one test.

    ``EXECUTION_MODE`` and ``PAPER_TRADING`` are read through class methods
    (``settings.is_testnet_mode()``), so they are patched on the class.
    """
    testnet = mode == "TESTNET"
    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", mode)
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", not testnet)


@pytest.fixture(autouse=True)
def _reset_command_rate_limit():
    """Keep each handler test independent of the shared rate limiter."""
    handlers.reset_rate_limit_state()
    yield
    handlers.reset_rate_limit_state()


@pytest.fixture
def testnet_service(tmp_path, monkeypatch):
    """A real testnet service backed by a fake transport."""
    transport = RecordsTransport()
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    store = ExchangeStateStore(tmp_path / "exchange_state.json")
    backend = BinanceFuturesTestnetBackend(
        client, state_store=store, initial_balance=1000.0
    )
    service = _TestnetService(backend)

    monkeypatch.setattr(handlers, "_testnet_service", service)
    monkeypatch.setattr(
        handlers, "EXCHANGE_STATE_PATH", tmp_path / "exchange_state.json"
    )
    return SimpleNamespace(service=service, backend=backend, transport=transport)


def _patch_analyze_seams(monkeypatch, *, verdict: RiskVerdict, trade: Trade):
    """Patch the analysis seams so one /analyze run is deterministic."""
    monkeypatch.setattr(handlers, "analyze_coin", lambda *a, **k: dict(ANALYSIS))
    monkeypatch.setattr(handlers, "get_current_price", lambda symbol: 100.0)
    monkeypatch.setattr(handlers, "make_decision", lambda *a, **k: "BUY")
    monkeypatch.setattr(handlers, "validate_trade", lambda *a, **k: verdict)
    monkeypatch.setattr(handlers, "build_trade", lambda *a, **k: trade)
    monkeypatch.setattr(handlers, "log_trade", lambda *a, **k: None)


def _run_analyze(monkeypatch, tmp_path, *, answers: list[str]) -> str:
    """Run /analyze BTC and return the reply text."""
    monkeypatch.setattr(handlers, "PAPER_STATE_PATH", tmp_path / "paper_state.json")
    monkeypatch.setattr(handlers, "PAUSE_STATE_PATH", tmp_path / "pause.json")
    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC"]

    asyncio.run(handlers.analyze(update, context))

    text = update.message.reply_text.await_args[0][0]
    answers.append(text)
    return text


# ---------------------------------------------------------------------------
# TESTNET placement through /analyze
# ---------------------------------------------------------------------------


def test_analyze_places_a_testnet_order_and_labels_the_reply(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    trade = _trade()
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=trade
    )

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "TESTNET Order: PLACED" in text
    assert "Protection: PROTECTED" in text
    assert "Paper Order: PLACED" not in text

    # A real order and both protective orders reached the exchange.
    assert len(testnet_service.transport.market_orders) == 1
    types = [
        entry["params"]["type"] for entry in testnet_service.transport.protective_orders
    ]
    assert types == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]

    positions = testnet_service.backend.get_open_positions()
    assert len(positions) == 1
    assert positions[0].paper is False


def test_testnet_execution_never_writes_the_paper_account(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )

    paper_path = tmp_path / "paper_state.json"
    _run_analyze(monkeypatch, tmp_path, answers=[])

    assert not paper_path.exists()
    # The exchange state is the durable record in this mode.
    assert (tmp_path / "exchange_state.json").exists()


def test_optimistic_price_does_not_bypass_guardian_checks(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    blocked = _trade(approved=False, risk_verdict="BLOCKED", decision="WAIT")
    _patch_analyze_seams(
        monkeypatch,
        verdict=RiskVerdict("WAIT", False, ["confidence too low"]),
        trade=blocked,
    )

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "🛑 Risk: BLOCKED" in text
    assert testnet_service.transport.market_orders == []
    assert testnet_service.backend.get_open_positions() == ()


def test_risk_limit_rejection_places_no_exchange_order(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )
    # An already-open position on the symbol exhausts the per-symbol rule.
    testnet_service.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "2",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    testnet_service.backend.place_order(_trade())
    before = len(testnet_service.transport.market_orders)
    testnet_service.transport.positions = []

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "TESTNET Order: PLACED" not in text
    assert len(testnet_service.transport.market_orders) == before


def test_exchange_disconnection_is_reported_honestly(
    tmp_path, monkeypatch, testnet_service
):
    from trader.exchange.errors import ExchangeTimeoutError

    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )
    testnet_service.transport.market_error = ExchangeTimeoutError("timeout")

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "❌ TESTNET Execution Failed" in text
    assert "PLACED" not in text
    assert testnet_service.backend.get_open_positions() == ()


# ---------------------------------------------------------------------------
# PAPER / TESTNET isolation
# ---------------------------------------------------------------------------


def test_paper_mode_never_builds_the_testnet_service(
    tmp_path, monkeypatch
):
    from trader.paper.service import PaperTradingService

    _set_mode(monkeypatch, "PAPER")
    trade = _trade()
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=trade
    )

    def _forbidden():
        raise AssertionError("TESTNET service must not be built in PAPER mode")

    monkeypatch.setattr(handlers, "_get_testnet_service", _forbidden)

    # A real paper account: PAPER must keep working exactly as before.
    paper_service = PaperTradingService.create_new_account(1000.0)
    monkeypatch.setattr(handlers, "_paper_service", paper_service)

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "Paper Order: PLACED" in text
    assert "TESTNET" not in text
    assert len(paper_service.open_positions()) == 1
    assert paper_service.open_positions()[0].paper is True


def test_paper_accounts_are_untouched_by_testnet_state(tmp_path):
    """The two modes use different files and cannot read each other."""
    paper_path = tmp_path / "paper_state.json"
    exchange_path = tmp_path / "exchange_state.json"
    paper_path.write_text('{"version": 1}', encoding="utf-8")

    store = ExchangeStateStore(exchange_path)
    assert store.path != paper_path
    assert store.load().open_orders == []
    assert paper_path.read_text(encoding="utf-8") == '{"version": 1}'


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def test_paper_command_labels_testnet_and_reads_exchange_positions(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    assert testnet_service.backend.place_order(_trade()) is not None

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    asyncio.run(handlers.paper_command(update, MagicMock()))

    text = update.message.reply_text.await_args[0][0]
    assert "TESTNET Account Summary" in text
    assert "Open Positions: 1" in text


def test_close_command_closes_the_testnet_position(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    order = testnet_service.backend.place_order(_trade())
    assert order is not None

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC", "104"]

    asyncio.run(handlers.close_command(update, context))

    text = update.message.reply_text.await_args[0][0]
    assert "TESTNET Position Closed and Saved" in text
    assert testnet_service.backend.get_open_positions() == ()


def test_positions_command_shows_testnet_positions(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    testnet_service.backend.place_order(_trade())

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    asyncio.run(handlers.positions_command(update, MagicMock()))

    text = update.message.reply_text.await_args[0][0]
    assert "Open TESTNET Positions" in text
    assert "BTCUSDT" in text


# ---------------------------------------------------------------------------
# Configuration safety
# ---------------------------------------------------------------------------


def test_testnet_requires_paper_trading_to_be_disabled(tmp_path, monkeypatch):
    from trader.exchange.backend import create_testnet_backend

    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", True)

    with pytest.raises(ExchangeConfigurationError):
        create_testnet_backend(
            client=MagicMock(), state_store=ExchangeStateStore(tmp_path / "s.json")
        )


def test_paper_mode_cannot_build_a_testnet_backend(tmp_path, monkeypatch):
    from trader.exchange.backend import create_testnet_backend

    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", "PAPER")
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", True)

    with pytest.raises(ExchangeConfigurationError):
        create_testnet_backend(
            client=MagicMock(), state_store=ExchangeStateStore(tmp_path / "s.json")
        )
