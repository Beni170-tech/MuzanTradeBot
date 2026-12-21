"""Tests for TASK F8: the automatic TESTNET position monitor.

The monitor has exactly one job: call the existing exchange
reconciliation on an interval. These tests cover its lifecycle, that it
never places an order, that a Binance failure keeps entries blocked
without killing the loop, and that it never releases a safety block
without confirmed exchange evidence.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# The integration cases below reuse the fake transport harness from the
# exchange safety suite. The tests directory is not a package, so make it
# importable when this file runs on its own.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trader.exchange.backend import ReconciliationReport
from trader.exchange.errors import ExchangeError, ExchangeTransportError
from trader.exchange.monitor import TestnetPositionMonitor as ExchangeMonitor
from trader.exchange.service import TestnetTradingService as TradingService


class _Service:
    """Minimal service stand-in with a trap for order submission."""

    def __init__(self, *, error=None, report=None) -> None:
        self.calls = 0
        self.error = error
        self.report = report if report is not None else ReconciliationReport()
        self.placed_orders = 0

    def reconcile(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.report

    def place_order(self, trade):
        self.placed_orders += 1
        raise AssertionError("the monitor must never place an order")


class _Recorder:
    """Stand-in alert manager that records every alert it is sent."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def testnet_position_closed(self, order_id: str) -> None:
        self.calls.append(("testnet_position_closed", (order_id,)))

    async def testnet_unprotected_position(self, order_id: str) -> None:
        self.calls.append(("testnet_unprotected_position", (order_id,)))

    async def testnet_quantity_mismatch(self, order_id: str) -> None:
        self.calls.append(("testnet_quantity_mismatch", (order_id,)))

    async def testnet_untracked_position(self, symbol: str) -> None:
        self.calls.append(("testnet_untracked_position", (symbol,)))

    async def testnet_entries_blocked(self, reason: str) -> None:
        self.calls.append(("testnet_entries_blocked", (reason,)))


# ---------------------------------------------------------------------------
# Construction and one-cycle behaviour
# ---------------------------------------------------------------------------


def test_interval_must_be_positive():
    with pytest.raises(ValueError, match="must be positive"):
        ExchangeMonitor(_Service(), interval_seconds=0)
    with pytest.raises(ValueError, match="must be positive"):
        ExchangeMonitor(_Service(), interval_seconds=-1)


def test_one_cycle_calls_reconciliation_once_and_returns_its_report():
    report = ReconciliationReport(matched=("BINANCE-1",))
    service = _Service(report=report)
    monitor = ExchangeMonitor(service, interval_seconds=10)

    result = asyncio.run(monitor.run_cycle())

    assert result is report
    assert service.calls == 1


def test_monitor_never_places_an_order():
    service = _Service()
    monitor = ExchangeMonitor(service, interval_seconds=10)

    for _ in range(3):
        asyncio.run(monitor.run_cycle())

    assert service.calls == 3
    assert service.placed_orders == 0


def test_failed_cycle_is_swallowed_and_the_next_cycle_still_runs():
    service = _Service(error=ExchangeTransportError("binance unavailable"))
    monitor = ExchangeMonitor(service, interval_seconds=10)

    assert asyncio.run(monitor.run_cycle()) is None
    assert asyncio.run(monitor.run_cycle()) is None
    assert service.calls == 2

    service.error = None
    assert asyncio.run(monitor.run_cycle()) is not None
    assert service.calls == 3


def test_unexpected_error_does_not_escape_the_cycle():
    class _Broken(_Service):
        def reconcile(self):
            self.calls += 1
            raise RuntimeError("bug in reconciliation")

    service = _Broken()
    monitor = ExchangeMonitor(service, interval_seconds=10)

    assert asyncio.run(monitor.run_cycle()) is None


# ---------------------------------------------------------------------------
# Lifecycle: start, duplicate start, stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_reconciles_then_stops_cleanly():
    service = _Service()
    monitor = ExchangeMonitor(service, interval_seconds=0.01)

    monitor.start()
    for _ in range(100):
        if service.calls:
            break
        await asyncio.sleep(0.01)

    assert service.calls >= 1
    assert monitor.is_running is True

    await monitor.aclose()

    assert monitor.is_running is False
    assert monitor._task is None


@pytest.mark.asyncio
async def test_duplicate_start_keeps_one_task():
    monitor = ExchangeMonitor(_Service(), interval_seconds=0.05)

    monitor.start()
    first_task = monitor._task
    monitor.start()

    assert monitor._task is first_task

    await monitor.aclose()


@pytest.mark.asyncio
async def test_failed_reconciliation_keeps_the_loop_alive():
    service = _Service(error=ExchangeError("read failed"))
    monitor = ExchangeMonitor(service, interval_seconds=0.01)

    monitor.start()
    for _ in range(100):
        if service.calls >= 2:
            break
        await asyncio.sleep(0.01)

    # The failure was retried by a later cycle instead of ending the task.
    assert service.calls >= 2
    assert monitor.is_running is True

    await monitor.aclose()

    assert monitor.is_running is False


# ---------------------------------------------------------------------------
# Against the real backend: blocks survive a failure, evidence releases them
# ---------------------------------------------------------------------------


def test_failed_reconciliation_keeps_entries_blocked(tmp_path):
    from test_exchange_execution_safety import _toggle_harness, _trade

    harness = _toggle_harness(tmp_path)
    harness.transport.fail_position_reads = True
    service = TradingService(harness.backend)
    monitor = ExchangeMonitor(service, interval_seconds=10)

    assert asyncio.run(monitor.run_cycle()) is None
    assert harness.backend.entries_blocked_reason == "exchange_state_unverified"

    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "exchange_state_unverified"
    assert len(harness.transport.market_orders) == market_calls

    # The monitor survives the failure and a later readable cycle clears
    # the account block, with positive exchange evidence.
    harness.transport.fail_position_reads = False
    assert asyncio.run(monitor.run_cycle()) is not None
    assert harness.backend.entries_blocked_reason is None


def test_cycle_does_not_release_a_duplicate_block_without_evidence(tmp_path):
    from test_exchange_execution_safety import (
        _conflicted_one_way_harness,
        _live_position,
        _resting_protection,
        _trade,
    )

    harness, pending_short, tracked = _conflicted_one_way_harness(tmp_path)
    assert (
        harness.backend.place_order(_trade(side="SHORT", position_size=1.0))
        is None
    )
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }

    # The tracked position is still open and protected, but the adoption
    # conflict is unresolved, so the symbol block must survive the cycle.
    harness.transport.positions = [_live_position(amount="2")]
    _resting_protection(harness, harness.backend.protection_for(tracked))
    monitor = ExchangeMonitor(
        TradingService(harness.backend), interval_seconds=10
    )

    report = asyncio.run(monitor.run_cycle())

    assert report is not None
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    assert harness.backend._submissions[pending_short] == "unknown"
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert len(harness.transport.market_orders) == market_calls


def test_cycle_records_a_position_the_exchange_closed(tmp_path):
    from test_exchange_execution_safety import Harness, _trade

    harness = Harness(tmp_path)
    assert harness.backend.reconcile_positions() is not None
    order = harness.backend.place_order(_trade(position_size=1.0))
    assert order is not None
    assert harness.backend.get_open_positions() == (order,)

    # The exchange-side stop or target fired while the bot was idle.
    harness.transport.positions = []
    harness.transport.open_algo_orders = []
    monitor = ExchangeMonitor(
        TradingService(harness.backend), interval_seconds=10
    )

    report = asyncio.run(monitor.run_cycle())

    assert report is not None
    assert order.order_id in report.closed_locally
    assert harness.backend.get_open_positions() == ()


# ---------------------------------------------------------------------------
# Bot wiring: TESTNET only, never PAPER, never both
# ---------------------------------------------------------------------------


def test_build_returns_none_in_paper_mode(monkeypatch):
    import telegram_bot.bot as bot_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: False)
    assert bot_module._build_testnet_monitor() is None


def test_build_returns_none_when_paper_trading_is_true(monkeypatch):
    import telegram_bot.bot as bot_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)
    monkeypatch.setattr(bot_module.settings, "PAPER_TRADING", True)
    assert bot_module._build_testnet_monitor() is None


def test_build_returns_none_when_interval_is_not_positive(monkeypatch):
    import telegram_bot.bot as bot_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)
    monkeypatch.setattr(bot_module.settings, "PAPER_TRADING", False)
    monkeypatch.setattr(
        bot_module.settings, "TESTNET_MONITOR_INTERVAL_SECONDS", 0.0
    )
    assert bot_module._build_testnet_monitor() is None


def test_build_uses_the_testnet_service_in_testnet_mode(monkeypatch):
    import telegram_bot.bot as bot_module
    import telegram_bot.handlers as handlers_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)
    monkeypatch.setattr(bot_module.settings, "PAPER_TRADING", False)
    monkeypatch.setattr(
        bot_module.settings, "TESTNET_MONITOR_INTERVAL_SECONDS", 5.0
    )
    service = MagicMock()
    monkeypatch.setattr(
        handlers_module, "_get_testnet_service", lambda: service
    )

    monitor = bot_module._build_testnet_monitor()

    assert isinstance(monitor, ExchangeMonitor)
    assert monitor._interval == 5.0
    assert monitor._reconcile == service.reconcile


def test_build_returns_none_when_the_testnet_service_fails(monkeypatch):
    import telegram_bot.bot as bot_module
    import telegram_bot.handlers as handlers_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)
    monkeypatch.setattr(bot_module.settings, "PAPER_TRADING", False)
    monkeypatch.setattr(
        bot_module.settings, "TESTNET_MONITOR_INTERVAL_SECONDS", 5.0
    )

    def _fail():
        raise ExchangeError("no credentials")

    monkeypatch.setattr(handlers_module, "_get_testnet_service", _fail)

    assert bot_module._build_testnet_monitor() is None


@pytest.mark.asyncio
async def test_hooks_start_and_stop_only_the_testnet_monitor(monkeypatch):
    import telegram_bot.bot as bot_module

    monitor = ExchangeMonitor(_Service(), interval_seconds=10)
    monkeypatch.setattr(bot_module, "_paper_monitor", None)
    monkeypatch.setattr(bot_module, "_testnet_monitor", monitor)

    await bot_module._start_paper_monitor(MagicMock())
    assert monitor.is_running is True

    await bot_module._shutdown_paper_monitor(MagicMock())
    assert monitor.is_running is False


def test_status_reports_the_testnet_monitor_in_testnet_mode(monkeypatch):
    import telegram_bot.bot as bot_module

    monitor = ExchangeMonitor(_Service(), interval_seconds=10)
    monkeypatch.setattr(bot_module, "_paper_monitor", MagicMock(is_running=True))
    monkeypatch.setattr(bot_module, "_testnet_monitor", monitor)
    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)

    assert bot_module._monitor_status() == "stopped"

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: False)
    assert bot_module._monitor_status() == "running"


# ---------------------------------------------------------------------------
# Alerts (TASK F9): one alert per finding, never repeated every cycle
# ---------------------------------------------------------------------------


def test_build_passes_the_shared_alert_manager(monkeypatch):
    import telegram_bot.bot as bot_module
    import telegram_bot.handlers as handlers_module

    monkeypatch.setattr(bot_module.settings, "is_testnet_mode", lambda: True)
    monkeypatch.setattr(bot_module.settings, "PAPER_TRADING", False)
    monkeypatch.setattr(
        bot_module.settings, "TESTNET_MONITOR_INTERVAL_SECONDS", 5.0
    )
    alerts = _Recorder()
    monkeypatch.setattr(
        handlers_module, "_get_testnet_service", lambda: MagicMock()
    )
    monkeypatch.setattr(
        handlers_module, "_get_alert_manager", lambda: alerts
    )

    monitor = bot_module._build_testnet_monitor()

    assert monitor is not None
    assert monitor._alerts is alerts


def _finding_report():
    """A report with one of every F9 finding."""
    from types import SimpleNamespace

    return ReconciliationReport(
        closed_locally=("MTB-CLOSED",),
        unprotected=("MTB-UNPROTECTED",),
        quantity_mismatches=("MTB-MISMATCH",),
        untracked_positions=(SimpleNamespace(symbol="ETHUSDT"),),
    )


def test_cycle_alerts_every_finding_once():
    alerts = _Recorder()
    service = _Service(report=_finding_report())
    monitor = ExchangeMonitor(service, interval_seconds=10, alert_manager=alerts)

    assert asyncio.run(monitor.run_cycle()) is not None

    assert alerts.calls == [
        ("testnet_position_closed", ("MTB-CLOSED",)),
        ("testnet_unprotected_position", ("MTB-UNPROTECTED",)),
        ("testnet_quantity_mismatch", ("MTB-MISMATCH",)),
        ("testnet_untracked_position", ("ETHUSDT",)),
    ]


def test_repeated_cycles_do_not_repeat_the_same_alerts():
    alerts = _Recorder()
    service = _Service(report=_finding_report())
    monitor = ExchangeMonitor(service, interval_seconds=10, alert_manager=alerts)

    for _ in range(5):
        assert asyncio.run(monitor.run_cycle()) is not None

    # Five reconciliation cycles, four findings, four alerts.
    assert service.calls == 5
    assert len(alerts.calls) == 4


def test_a_cleared_finding_alerts_again_when_it_comes_back():
    alerts = _Recorder()
    service = _Service(report=ReconciliationReport(unprotected=("MTB-1",)))
    monitor = ExchangeMonitor(service, interval_seconds=10, alert_manager=alerts)

    asyncio.run(monitor.run_cycle())
    assert alerts.calls == [("testnet_unprotected_position", ("MTB-1",))]

    # The position is protected again: the finding clears.
    service.report = ReconciliationReport(matched=("MTB-1",))
    asyncio.run(monitor.run_cycle())
    assert len(alerts.calls) == 1

    # It loses protection a second time: the user hears about it again.
    service.report = ReconciliationReport(unprotected=("MTB-1",))
    asyncio.run(monitor.run_cycle())
    assert alerts.calls == [
        ("testnet_unprotected_position", ("MTB-1",)),
        ("testnet_unprotected_position", ("MTB-1",)),
    ]


def test_failed_cycle_alerts_blocked_entries_once():
    alerts = _Recorder()
    service = _Service(error=ExchangeTransportError("binance unavailable"))
    monitor = ExchangeMonitor(service, interval_seconds=10, alert_manager=alerts)

    for _ in range(4):
        assert asyncio.run(monitor.run_cycle()) is None

    assert alerts.calls == [
        ("testnet_entries_blocked", ("exchange_state_unverified",))
    ]


def test_blocked_alert_repeats_only_after_a_successful_cycle():
    alerts = _Recorder()
    service = _Service(error=ExchangeTransportError("down"))
    monitor = ExchangeMonitor(service, interval_seconds=10, alert_manager=alerts)

    asyncio.run(monitor.run_cycle())
    asyncio.run(monitor.run_cycle())
    assert len(alerts.calls) == 1

    service.error = None
    asyncio.run(monitor.run_cycle())

    service.error = ExchangeTransportError("down again")
    asyncio.run(monitor.run_cycle())

    assert alerts.calls == [
        ("testnet_entries_blocked", ("exchange_state_unverified",)),
        ("testnet_entries_blocked", ("exchange_state_unverified",)),
    ]


def test_alerts_never_place_close_or_cancel_an_order():
    class _TrappedService(_Service):
        def place_order(self, trade):
            raise AssertionError("alerts must never place an order")

        def close_position(self, *args, **kwargs):
            raise AssertionError("alerts must never close a position")

        def cancel_order(self, *args, **kwargs):
            raise AssertionError("alerts must never cancel an order")

    service = _TrappedService(report=_finding_report())
    monitor = ExchangeMonitor(
        service, interval_seconds=10, alert_manager=_Recorder()
    )

    assert asyncio.run(monitor.run_cycle()) is not None
    assert service.calls == 1


def test_a_failing_alert_does_not_break_the_cycle():
    class _Broken(_Recorder):
        async def testnet_unprotected_position(self, order_id):
            raise RuntimeError("telegram is down")

    service = _Service(report=ReconciliationReport(unprotected=("MTB-1",)))
    monitor = ExchangeMonitor(
        service, interval_seconds=10, alert_manager=_Broken()
    )

    report = asyncio.run(monitor.run_cycle())

    assert report is not None
    assert service.calls == 1


def test_monitor_without_an_alert_manager_still_reconciles():
    service = _Service(report=_finding_report())
    monitor = ExchangeMonitor(service, interval_seconds=10)

    assert asyncio.run(monitor.run_cycle()) is not None
    assert service.calls == 1


def test_real_alert_manager_delivers_the_alert_text():
    from alerts.manager import AlertManager

    class _Notifier:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def send(self, text: str) -> None:
            self.texts.append(text)

    notifier = _Notifier()
    monitor = ExchangeMonitor(
        _Service(report=ReconciliationReport(closed_locally=("MTB-CLOSED",))),
        interval_seconds=10,
        alert_manager=AlertManager(notifier, enabled=True),
    )

    asyncio.run(monitor.run_cycle())

    assert len(notifier.texts) == 1
    assert "TESTNET Position Closed" in notifier.texts[0]
    assert "MTB-CLOSED" in notifier.texts[0]


def test_disabled_alerts_deliver_nothing():
    from alerts.manager import AlertManager

    class _Notifier:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def send(self, text: str) -> None:
            self.texts.append(text)

    notifier = _Notifier()
    monitor = ExchangeMonitor(
        _Service(report=_finding_report()),
        interval_seconds=10,
        alert_manager=AlertManager(notifier, enabled=False),
    )

    asyncio.run(monitor.run_cycle())

    assert notifier.texts == []


def test_cycle_alerts_a_position_closed_by_the_exchange(tmp_path):
    from test_exchange_execution_safety import Harness, _trade

    harness = Harness(tmp_path)
    assert harness.backend.reconcile_positions() is not None
    order = harness.backend.place_order(_trade(position_size=1.0))
    assert order is not None

    harness.transport.positions = []
    harness.transport.open_algo_orders = []
    alerts = _Recorder()
    monitor = ExchangeMonitor(
        TradingService(harness.backend),
        interval_seconds=10,
        alert_manager=alerts,
    )

    report = asyncio.run(monitor.run_cycle())
    assert report is not None
    assert order.order_id in alerts.calls[0][1]
    assert alerts.calls[0][0] == "testnet_position_closed"

    # A second cycle has nothing new to say about the same closure.
    asyncio.run(monitor.run_cycle())
    assert len(alerts.calls) == 1
