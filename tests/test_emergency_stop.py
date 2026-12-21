"""Focused tests for the TESTNET emergency stop (TASK F10, stage 1).

The emergency stop must block every new entry, must survive a restart, and
must never be cleared by a successful reconciliation. Only an explicit
operator /resume, after a clean exchange verification, may release it.

No test needs credentials or network access.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
from config.settings import settings
from dashboard.status import format_status_message
from journal.journal import JournalStatus
from tests.test_exchange_execution_safety import CREDS, RecordsTransport
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    EmergencyStopChangedError,
    ExchangeError,
    ExchangeStateError,
)
from trader.exchange.service import TestnetTradingService as _TestnetService
from trader.exchange.state import ExchangeStateStore
from trader.paper.pause import PauseState
from trader.trade import Trade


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
    testnet = mode == "TESTNET"
    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", mode)
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", not testnet)


@pytest.fixture(autouse=True)
def _reset_command_rate_limit():
    handlers.reset_rate_limit_state()
    yield
    handlers.reset_rate_limit_state()


@pytest.fixture
def harness(tmp_path):
    """A real backend with a fake transport and a temp state file."""
    transport = RecordsTransport()
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    store = ExchangeStateStore(tmp_path / "exchange_state.json")
    backend = BinanceFuturesTestnetBackend(
        client, state_store=store, initial_balance=1000.0
    )
    return SimpleNamespace(
        backend=backend, transport=transport, store=store, path=tmp_path
    )


def _reply(update) -> str:
    return update.message.reply_text.await_args[0][0]


def _update() -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    return update


# ---------------------------------------------------------------------------
# Backend: the lock itself
# ---------------------------------------------------------------------------


def test_emergency_stop_blocks_entries_without_sending_an_order(harness):
    backend = harness.backend

    backend.emergency_stop("operator_emergency_stop")

    assert backend.place_order(_trade()) is None
    assert backend.last_rejection == "operator_emergency_stop"
    assert harness.transport.market_orders == []
    assert backend.entries_locked_reason == "operator_emergency_stop"
    assert "operator_emergency_stop" in backend.posture()


def test_reconciliation_never_clears_the_emergency_lock(harness):
    backend = harness.backend
    backend.block_new_entries("startup_reconcile_failed")
    backend.emergency_stop("operator_emergency_stop")

    backend.reconcile_positions()

    # The ordinary block is cleared by positive evidence...
    assert backend.entries_locked_reason == "operator_emergency_stop"
    # ...but the operator lock survives.
    backend.clear_emergency_stop()
    assert backend.entries_blocked_reason is None


def test_emergency_lock_survives_a_restart(harness):
    harness.backend.emergency_stop("operator_emergency_stop")

    restarted = BinanceFuturesTestnetBackend(
        harness.backend.client, state_store=harness.store, initial_balance=1000.0
    )

    assert restarted.entries_locked_reason == "operator_emergency_stop"
    assert restarted.place_order(_trade()) is None
    assert restarted.last_rejection == "operator_emergency_stop"


def test_old_state_file_without_the_lock_loads_as_unlocked(tmp_path):
    path = tmp_path / "exchange_state.json"
    path.write_text(json.dumps({"version": 1}), encoding="utf-8")

    snapshot = ExchangeStateStore(path).load()

    assert snapshot.entries_locked_reason is None


def test_clear_emergency_stop_restores_the_backend_gate(harness):
    backend = harness.backend
    backend.emergency_stop("operator_emergency_stop")

    backend.clear_emergency_stop()

    assert backend.entries_locked_reason is None
    # The gate no longer stops at the lock: an invalid trade reaches the
    # ordinary validation rejection instead.
    assert backend.place_order(None) is None
    assert backend.last_rejection == "invalid_trade"


def test_unpersisted_emergency_stop_still_blocks_in_memory(
    harness, monkeypatch
):
    backend = harness.backend

    def _fail():
        raise ExchangeStateError("disk unavailable")

    monkeypatch.setattr(backend, "_persist", _fail)

    with pytest.raises(ExchangeStateError):
        backend.emergency_stop("operator_emergency_stop")

    assert backend.entries_locked_reason == "operator_emergency_stop"
    assert backend.place_order(_trade()) is None


# ---------------------------------------------------------------------------
# Telegram: /emergency_stop
# ---------------------------------------------------------------------------


def test_emergency_stop_command_refuses_in_paper_mode(monkeypatch):
    _set_mode(monkeypatch, "PAPER")
    service = MagicMock()
    monkeypatch.setattr(handlers, "_get_trading_service", lambda: service)

    update = _update()
    asyncio.run(handlers.emergency_stop_command(update, MagicMock()))

    assert "TESTNET only" in _reply(update)
    assert service.emergency_stop.call_count == 0


def test_emergency_stop_command_engages_the_lock_and_sends_no_order(
    monkeypatch, harness
):
    _set_mode(monkeypatch, "TESTNET")
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )

    update = _update()
    asyncio.run(handlers.emergency_stop_command(update, MagicMock()))

    text = _reply(update)
    assert "EMERGENCY STOP ENGAGED" in text
    assert "No order was sent" in text
    assert harness.backend.entries_locked_reason == "operator_emergency_stop"
    assert harness.transport.market_orders == []


# ---------------------------------------------------------------------------
# Telegram: /resume is the only way out
# ---------------------------------------------------------------------------


def _patch_pause_path(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(handlers, "PAUSE_STATE_PATH", tmp_path / "pause.json")


def test_resume_refuses_when_the_exchange_cannot_be_verified(
    monkeypatch, harness, tmp_path
):
    _set_mode(monkeypatch, "TESTNET")
    harness.backend.emergency_stop("operator_emergency_stop")
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )
    _patch_pause_path(monkeypatch, tmp_path)

    def _unreachable():
        raise ExchangeError("exchange down")

    monkeypatch.setattr(harness.backend, "reconcile_positions", _unreachable)

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    assert "Resume refused" in _reply(update)
    assert harness.backend.entries_locked_reason == "operator_emergency_stop"


def test_resume_refuses_while_a_position_is_still_open(
    monkeypatch, harness, tmp_path
):
    _set_mode(monkeypatch, "TESTNET")
    harness.backend.emergency_stop("operator_emergency_stop")
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )
    _patch_pause_path(monkeypatch, tmp_path)
    monkeypatch.setattr(
        harness.backend, "get_open_positions", lambda: (object(),)
    )

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    assert "open positions remain" in _reply(update)
    assert harness.backend.entries_locked_reason == "operator_emergency_stop"


def test_resume_releases_the_lock_only_after_a_clean_check(
    monkeypatch, harness, tmp_path
):
    _set_mode(monkeypatch, "TESTNET")
    harness.backend.emergency_stop("operator_emergency_stop")
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )
    _patch_pause_path(monkeypatch, tmp_path)

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    assert "resumed" in _reply(update)
    assert harness.backend.entries_locked_reason is None


# ---------------------------------------------------------------------------
# /resume epoch guard (TASK F10, stage 3 item 1)
# ---------------------------------------------------------------------------


def test_resume_releases_the_lock_engagement_it_verified(
    monkeypatch, harness, tmp_path
):
    """A normal resume clears the stop and leaves the epoch where it was."""
    _set_mode(monkeypatch, "TESTNET")
    harness.backend.emergency_stop("operator_emergency_stop")
    epoch_before = harness.backend.lock_epoch
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )
    _patch_pause_path(monkeypatch, tmp_path)

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    assert "resumed" in _reply(update)
    assert harness.backend.entries_locked_reason is None
    assert harness.backend.lock_epoch == epoch_before


def test_resume_refuses_when_a_newer_stop_was_engaged_while_verifying(
    monkeypatch, harness, tmp_path
):
    """A stop engaged during verification is never released by that resume."""
    _set_mode(monkeypatch, "TESTNET")
    harness.backend.emergency_stop("operator_emergency_stop")
    epoch_before = harness.backend.lock_epoch
    monkeypatch.setattr(
        handlers, "_testnet_service", _TestnetService(harness.backend)
    )
    _patch_pause_path(monkeypatch, tmp_path)

    original = harness.backend.reconcile_positions

    def _re_stop():
        # The operator engages the stop again mid-verification.
        harness.backend.emergency_stop("second_operator_emergency_stop")
        return original()

    monkeypatch.setattr(harness.backend, "reconcile_positions", _re_stop)

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    text = _reply(update)
    assert "Resume refused" in text
    assert "stop changed" in text
    assert harness.backend.entries_locked_reason == (
        "second_operator_emergency_stop"
    )
    assert harness.backend.lock_epoch == epoch_before + 1


def test_repeated_engagement_stales_the_earlier_epoch(harness):
    """Every engagement advances the epoch; only the current one can clear."""
    backend = harness.backend
    assert backend.lock_epoch == 0

    backend.emergency_stop("first")
    first = backend.lock_epoch
    backend.emergency_stop("second")
    second = backend.lock_epoch

    assert first == 1 and second == 2

    with pytest.raises(EmergencyStopChangedError):
        backend.clear_emergency_stop(first)
    assert backend.entries_locked_reason == "second"

    backend.clear_emergency_stop(second)
    assert backend.entries_locked_reason is None


def test_resume_in_paper_mode_never_touches_the_testnet_backend(
    monkeypatch, tmp_path
):
    _set_mode(monkeypatch, "PAPER")
    _patch_pause_path(monkeypatch, tmp_path)
    monkeypatch.setattr(
        handlers, "_testnet_service", MagicMock(name="must_not_be_used")
    )

    update = _update()
    asyncio.run(handlers.resume_command(update, MagicMock()))

    assert "resumed" in _reply(update)
    assert (tmp_path / "pause.json").exists()


# ---------------------------------------------------------------------------
# /status shows the lock without changing the PAPER text
# ---------------------------------------------------------------------------


def _render_status(**overrides) -> str:
    values = dict(
        execution_mode="TESTNET",
        paper_trading=False,
        guardian_mode=True,
        authorization="1 chat id configured",
        pause=PauseState(paused=False),
        monitor_status="running",
        monitor_interval=45.0,
        balance=1000.0,
        open_positions=0,
        closed_trades=0,
        journal=JournalStatus(
            path=Path("logs/trade_journal.jsonl"),
            exists=False,
            size_bytes=0,
            rotated_files=0,
            last_write_at=None,
            last_error=None,
        ),
        rate_limit_commands=12,
        rate_limit_window=10.0,
    )
    values.update(overrides)
    return format_status_message(**values)


def test_status_shows_the_emergency_stop():
    message = _render_status(entries_lock="operator_emergency_stop")

    assert "Emergency stop: operator_emergency_stop" in message


def test_status_is_unchanged_without_an_emergency_stop():
    message = _render_status()

    assert "Emergency stop" not in message
