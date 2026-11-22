"""Gap-aware automatic exit accounting (Task 33, Finding A).

A stop-loss is a conditional market exit, so a market that gaps through
the level fills at the observed price, never at the untraded level. A
take-profit that gapped past its target fills at the observed price too.
These tests pin the resulting account arithmetic:

    - LONG stop fills at ``min(current_price, stop_loss)``.
    - SHORT stop fills at ``max(current_price, stop_loss)``.
    - LONG and SHORT take-profits fill at ``current_price``.
    - Realized PnL, the settled balance and equity all use that fill, so
      closing a position never changes equity just because it settled.
    - The monitor books the gapped fill for the breached order only.
    - The Task 32 daily-loss brake tests the realized loss the gap
      actually produced.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trader.paper.daily_risk import DailyRiskManager
from trader.paper.lifecycle import paper_position_check
from trader.paper.monitor import PaperPositionMonitor
from trader.paper.order import PaperOrderStatus
from trader.paper.service import PaperTradingService
from trader.trade import Trade

INITIAL_BALANCE = 1000.0
ENTRY = 2000.0
QUANTITY = 0.1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _trade(
    symbol: str = "BTC",
    side: str = "LONG",
    price: float = ENTRY,
    quantity: float = QUANTITY,
    stop_loss: float = 1800.0,
    take_profit: float = 2400.0,
) -> Trade:
    """Build an approved paper trade with explicit SL/TP levels."""
    return Trade(
        symbol=symbol,
        price=price,
        trend="Bullish" if side == "LONG" else "Bearish",
        signal="BUY" if side == "LONG" else "SELL",
        confidence=80,
        decision="BUY" if side == "LONG" else "SELL",
        risk_verdict="APPROVED",
        position_size=quantity,
        stop_loss=stop_loss,
        take_profit=take_profit,
        side=side,
        approved=True,
        risk_reasons=[],
        timestamp="2026-01-01 00:00:00",
    )


def _service_with(*trades: Trade) -> PaperTradingService:
    """Return a fresh account holding the given placed trades."""
    service = PaperTradingService.create_new_account(INITIAL_BALANCE)
    for trade in trades:
        assert service.place_trade(trade) is not None
    return service


def _check(service: PaperTradingService, position, price: float, tmp_path: Path):
    """Run the real SL/TP check, persisting only to a temporary state file."""
    return paper_position_check(
        service, position, price, state_path=tmp_path / "paper_state.json"
    )


class _RecordingAlerts:
    """Minimal async alert sink; alerts are not under test here."""

    def __init__(self) -> None:
        self.events: list[tuple] = []

    async def stop_loss_triggered(self, order) -> None:
        self.events.append(("stop_loss", order.order_id))

    async def take_profit_triggered(self, order) -> None:
        self.events.append(("take_profit", order.order_id))

    async def trailing_stop_updated(self, symbol, old_stop, new_stop) -> None:
        self.events.append(("trailing", symbol, old_stop, new_stop))


# ---------------------------------------------------------------------------
# Stop-loss gaps and exact-level stops
# ---------------------------------------------------------------------------


def test_long_stop_gap_fills_at_the_observed_price(tmp_path):
    service = _service_with(_trade(side="LONG", stop_loss=1800.0))
    position = service.get_position("BTC")

    closed = _check(service, position, 1700.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.STOPPED
    assert closed.exit_price == pytest.approx(1700.0)
    assert closed.realized_pnl == pytest.approx(-30.0)
    assert service.summary().current_balance == pytest.approx(970.0)


def test_short_stop_gap_fills_at_the_observed_price(tmp_path):
    service = _service_with(
        _trade(side="SHORT", stop_loss=2200.0, take_profit=1600.0)
    )
    position = service.get_position("BTC")

    closed = _check(service, position, 2300.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.STOPPED
    assert closed.exit_price == pytest.approx(2300.0)
    assert closed.realized_pnl == pytest.approx(-30.0)
    assert service.summary().current_balance == pytest.approx(970.0)


def test_long_stop_at_the_exact_level_still_fills_at_the_level(tmp_path):
    service = _service_with(_trade(side="LONG", stop_loss=1800.0))
    position = service.get_position("BTC")

    closed = _check(service, position, 1800.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.STOPPED
    assert closed.exit_price == pytest.approx(1800.0)
    assert closed.realized_pnl == pytest.approx(-20.0)
    assert service.summary().current_balance == pytest.approx(980.0)


def test_short_stop_at_the_exact_level_still_fills_at_the_level(tmp_path):
    service = _service_with(
        _trade(side="SHORT", stop_loss=2200.0, take_profit=1600.0)
    )
    position = service.get_position("BTC")

    closed = _check(service, position, 2200.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.STOPPED
    assert closed.exit_price == pytest.approx(2200.0)
    assert closed.realized_pnl == pytest.approx(-20.0)
    assert service.summary().current_balance == pytest.approx(980.0)


# ---------------------------------------------------------------------------
# Take-profit gaps
# ---------------------------------------------------------------------------


def test_long_take_profit_gap_fills_at_the_observed_price(tmp_path):
    service = _service_with(_trade(side="LONG", take_profit=2200.0))
    position = service.get_position("BTC")

    closed = _check(service, position, 2300.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
    assert closed.exit_price == pytest.approx(2300.0)
    assert closed.realized_pnl == pytest.approx(30.0)
    assert service.summary().current_balance == pytest.approx(1030.0)


def test_short_take_profit_gap_fills_at_the_observed_price(tmp_path):
    service = _service_with(
        _trade(side="SHORT", stop_loss=2200.0, take_profit=1800.0)
    )
    position = service.get_position("BTC")

    closed = _check(service, position, 1700.0, tmp_path)

    assert closed is not None
    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
    assert closed.exit_price == pytest.approx(1700.0)
    assert closed.realized_pnl == pytest.approx(30.0)
    assert service.summary().current_balance == pytest.approx(1030.0)


# ---------------------------------------------------------------------------
# Equity continuity
# ---------------------------------------------------------------------------


def test_equity_is_continuous_across_a_gapped_stop(tmp_path):
    """Settling the exit must not change equity: only its source does."""
    service = _service_with(_trade(side="LONG", stop_loss=1800.0))
    position = service.get_position("BTC")

    # The same observed price is already the position's mark, so equity
    # before the close already carries the floating -30.
    assert position.mark_to_market(1700.0) is True
    equity_before = service.summary().equity
    assert equity_before == pytest.approx(970.0)

    closed = _check(service, position, 1700.0, tmp_path)

    assert closed is not None
    summary = service.summary()
    # Settled balance and total equity agree: no jump on settlement.
    assert summary.current_balance == pytest.approx(970.0)
    assert summary.equity == pytest.approx(equity_before)
    assert summary.open_pnl == pytest.approx(0.0)
    assert service.open_positions() == []


# ---------------------------------------------------------------------------
# Monitor path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monitor_books_the_gap_for_the_breached_order_only(tmp_path):
    """The monitor closes the breached order at the observed gapped price."""
    state_path = tmp_path / "paper_state.json"
    service = _service_with(
        _trade(quantity=0.1, stop_loss=1800.0),
        _trade(quantity=0.2, stop_loss=1500.0),
    )
    breached, untouched = service.open_positions()
    alerts = _RecordingAlerts()

    monitor = PaperPositionMonitor(
        service,
        alerts,
        price_provider=lambda symbol: 1700.0,
        state_path=state_path,
    )
    await monitor.monitor_open_positions()

    assert breached.status == PaperOrderStatus.STOPPED
    assert breached.exit_price == pytest.approx(1700.0)
    assert breached.realized_pnl == pytest.approx(-30.0)
    assert alerts.events == [("stop_loss", breached.order_id)]

    assert untouched.status == PaperOrderStatus.OPEN
    assert untouched.exit_price is None
    assert untouched.mark_price == pytest.approx(1700.0)
    assert service.open_positions() == [untouched]
    assert service.summary().current_balance == pytest.approx(970.0)

    # The booked gap is persisted, not just held in memory: reload the
    # state file through the service's own loading API and check that a
    # restart sees the same fill and the same settled balance.
    assert state_path.exists()
    reloaded = PaperTradingService.load_account(state_path)
    saved_closed = reloaded.closed_positions()
    assert len(saved_closed) == 1
    saved_breached = saved_closed[0]
    assert saved_breached.order_id == breached.order_id
    assert saved_breached.status == PaperOrderStatus.STOPPED
    assert saved_breached.exit_price == pytest.approx(1700.0)
    assert saved_breached.realized_pnl == pytest.approx(-30.0)
    assert reloaded.summary().current_balance == pytest.approx(970.0)

    saved_untouched = reloaded.get_position_by_id(untouched.order_id)
    assert saved_untouched is not None
    assert saved_untouched.status == PaperOrderStatus.OPEN


# ---------------------------------------------------------------------------
# Daily-loss brake (Task 32) sees the gapped realized loss
# ---------------------------------------------------------------------------


def test_daily_loss_brake_detects_the_gapped_realized_loss(tmp_path):
    service = _service_with(_trade(side="LONG", stop_loss=1800.0))
    position = service.get_position("BTC")

    closed = _check(service, position, 1700.0, tmp_path)
    assert closed is not None
    assert closed.realized_pnl == pytest.approx(-30.0)

    brake = DailyRiskManager(
        service.execution_backend(), daily_loss_limit=30.0
    )
    check = brake.evaluate()
    metrics = brake.metrics()

    # -20 (the untraded stop level) would have stayed inside the budget;
    # the gapped -30 spends it exactly, so the brake must halt entries.
    assert check.allowed is False
    assert metrics.day_loss == pytest.approx(-30.0)
    assert metrics.realized_pnl_today == pytest.approx(-30.0)
    assert metrics.loss_usage_percent == pytest.approx(100.0)
    assert metrics.remaining_budget == pytest.approx(0.0)
    assert metrics.breached is True
