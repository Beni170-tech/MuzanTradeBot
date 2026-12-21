"""TASK F10 Stage 3 / C1: TESTNET must never trail a stop locally.

TESTNET positions are protected by fixed exchange-side stop and target
orders. A local trailing update would move only the bot's own record,
leaving the exchange holding the original protective order while the
position is reported as protected by a stop the exchange does not hold.
These tests pin the capability guard that forbids it.
"""

from __future__ import annotations

import pytest

import telegram_bot.handlers as handlers
from telegram_bot.handlers import (
    _apply_trailing_stop,
    _apply_trailing_stop_to_position,
)
# Aliased so pytest does not try to collect the service class as a test
# class (its name starts with "Test").
from trader.exchange.service import TestnetTradingService as TradingService
from trader.paper.lifecycle import (
    apply_trailing_stop_to_position,
    is_trail_active,
)
from trader.paper.monitor import PaperPositionMonitor
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.paper.service import PaperTradingService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _position_at_one_r() -> PaperOrder:
    """An open LONG position exactly where activation would trigger.

    entry 100, stop 90 → 10R distance → the 1R price is 110; anything
    above it activates the trail and would move the stop to breakeven.
    """
    return PaperOrder(
        order_id="TEST-BTC-1",
        symbol="BTCUSDT",
        side=PaperOrderSide.LONG,
        quantity=0.01,
        entry_price=100.0,
        stop_loss=90.0,
        take_profit=130.0,
        status=PaperOrderStatus.OPEN,
        initial_risk_distance=10.0,
    )


class _NoLocalTrailingService:
    """Service stand-in that keeps its stops on the exchange."""

    supports_local_trailing_stop = False

    def __init__(self, position: PaperOrder) -> None:
        self._position = position
        self.save_calls = 0

    def get_position(self, symbol: str) -> PaperOrder | None:
        return self._position

    def save_account(self, path=None) -> None:
        self.save_calls += 1


class _FakeTestnetBackend:
    """Just enough backend for the real ``TestnetTradingService``."""

    def __init__(self, position: PaperOrder) -> None:
        self._position = position

    def get_open_positions(self):
        return [self._position]

    def get_open_positions_by_symbol(self, symbol):
        return [self._position]

    def close_order(self, *args, **kwargs):
        raise AssertionError("trailing must never close a testnet position")


class _OrderSubmissionSpyBackend:
    """Backend that records every exchange-side order write.

    Recording rather than raising is deliberate: the monitor isolates a
    failing position inside its per-position ``except``, so an exception
    here would be logged and swallowed and the test could pass while the
    exchange had in fact been touched.
    """

    def __init__(self, position: PaperOrder) -> None:
        self._position = position
        self.writes: list[tuple[str, tuple, dict]] = []

    # Reads the monitor and the service use to find open positions.
    def get_open_positions(self):
        return [self._position]

    def get_open_positions_by_symbol(self, symbol):
        return [self._position]

    def get_closed_positions(self):
        return []

    # Every path that would submit, re-price or close a protective order.
    def place_order(self, *args, **kwargs):
        self.writes.append(("place_order", args, kwargs))
        return None

    def close_order(self, *args, **kwargs):
        self.writes.append(("close_order", args, kwargs))
        return None

    def replace_order(self, *args, **kwargs):
        self.writes.append(("replace_order", args, kwargs))
        return None

    def cancel_order(self, *args, **kwargs):
        self.writes.append(("cancel_order", args, kwargs))
        return None


class _AlertRecorder:
    """Alert manager stand-in that records instead of sending."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def trailing_stop_updated(self, *args, **kwargs):
        self.calls.append("trailing_stop_updated")

    async def stop_loss_triggered(self, *args, **kwargs):
        self.calls.append("stop_loss_triggered")

    async def take_profit_triggered(self, *args, **kwargs):
        self.calls.append("take_profit_triggered")


# ---------------------------------------------------------------------------
# Capability declaration
# ---------------------------------------------------------------------------


def test_testnet_declares_no_local_trailing_and_paper_declares_it():
    testnet = TradingService(_FakeTestnetBackend(_position_at_one_r()))
    assert testnet.supports_local_trailing_stop is False

    paper = PaperTradingService.create_new_account(1000.0)
    assert paper.supports_local_trailing_stop is True


# ---------------------------------------------------------------------------
# Lifecycle guard
# ---------------------------------------------------------------------------


def test_apply_trailing_stop_to_position_never_moves_a_non_local_stop():
    position = _position_at_one_r()
    service = _NoLocalTrailingService(position)

    result = apply_trailing_stop_to_position(
        service, position, 115.0, state_path="/tmp/never-written.json"
    )

    assert result is None
    assert position.stop_loss == 90.0
    assert position.initial_risk_distance == 10.0
    assert "trailing_active" not in (position.notes or [])
    assert service.save_calls == 0


# ---------------------------------------------------------------------------
# Handler entry points
# ---------------------------------------------------------------------------


def test_handler_trailing_helpers_skip_the_testnet_service(monkeypatch):
    # Even when the mode gate is wrong or bypassed, the service's own
    # capability must still keep the TESTNET stop on the exchange.
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: False)

    position = _position_at_one_r()
    service = TradingService(_FakeTestnetBackend(position))

    assert _apply_trailing_stop(service, "BTCUSDT", 115.0) is None
    assert (
        _apply_trailing_stop_to_position(service, position, 115.0) is None
    )
    assert position.stop_loss == 90.0
    assert "trailing_active" not in (position.notes or [])


# ---------------------------------------------------------------------------
# Background monitor cycle (integration)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monitor_cycle_leaves_a_testnet_position_and_its_exchange_orders_alone():
    """The real monitor path must not trail or re-protect a TESTNET position.

    This drives ``PaperPositionMonitor.monitor_open_positions`` with a real
    ``TestnetTradingService`` at a price that would activate the PAPER
    trail (115 vs entry 100 / stop 90, 1R = 110), so the capability guard
    is reached through the production call chain rather than by calling
    the lifecycle helper directly.
    """
    position = _position_at_one_r()
    backend = _OrderSubmissionSpyBackend(position)
    service = TradingService(backend)
    alerts = _AlertRecorder()
    monitor = PaperPositionMonitor(
        service,
        alert_manager=alerts,
        price_provider=lambda symbol: 115.0,
        state_path="/tmp/never-written.json",
    )

    checked = await monitor.monitor_open_positions()

    # The cycle really ran and processed the position at the given price.
    assert checked == 1
    assert position.mark_price == 115.0

    # Local stop, risk baseline and trailing markers are untouched.
    assert position.stop_loss == 90.0
    assert position.initial_risk_distance == 10.0
    assert is_trail_active(position) is False
    assert "trailing_active" not in (position.notes or [])

    # Nothing was sent to the exchange and no alert was raised.
    assert backend.writes == []
    assert alerts.calls == []
