"""Focused tests for the single-read TESTNET account summary snapshot (C7.2)."""

from __future__ import annotations

import json

import pytest

from trader.exchange.auth import BinanceCredentials
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.service import TestnetTradingService as _TestnetService
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.trade import Trade

CREDS = BinanceCredentials(api_key="api-key-value", api_secret="api-secret-value")


class SummaryTransport:
    """Serves only the balance endpoint and records lock state during it."""

    def __init__(self, *, balance: float) -> None:
        self.balance = balance
        self.balance_requests = 0
        self.lock_probe = None
        self.lock_held_on_balance: bool | None = None

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        path = url.split("testnet.binancefuture.com", 1)[-1]
        if method == "GET" and path == "/fapi/v2/balance":
            self.balance_requests += 1
            if self.lock_probe is not None:
                self.lock_held_on_balance = self.lock_probe.held
            payload = [
                {
                    "asset": "USDT",
                    "balance": str(self.balance),
                    "availableBalance": str(self.balance),
                    "crossUnPnl": "0",
                }
            ]
            return HttpResponse(status=200, body=json.dumps(payload))
        raise AssertionError(f"Unexpected request: {method} {path}")


class CountingLock:
    """Context-manager probe that counts backend lock acquisitions."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.entries = 0
        self.held = False

    def __enter__(self):
        self._inner.acquire()
        self.entries += 1
        self.held = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.held = False
        self._inner.release()
        return False


def _make_backend(*, balance: float, initial_balance: float | None = None):
    transport = SummaryTransport(balance=balance)
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    backend = BinanceFuturesTestnetBackend(
        client, initial_balance=initial_balance
    )
    return backend, transport


def _trade() -> Trade:
    return Trade(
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
        risk_reasons=["live-reason"],
    )


def _open_order(*, mark_price: float = 110.0) -> PaperOrder:
    return PaperOrder(
        order_id="BINANCE-1",
        symbol="BTCUSDT",
        side=PaperOrderSide.LONG,
        quantity=2.0,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        status=PaperOrderStatus.OPEN,
        trade=_trade(),
        mark_price=mark_price,
        unrealized_pnl=20.0,
        paper=False,
        notes=["live-note"],
    )


def _closed_order() -> PaperOrder:
    return PaperOrder(
        order_id="BINANCE-2",
        symbol="BTCUSDT",
        side=PaperOrderSide.LONG,
        quantity=2.0,
        entry_price=100.0,
        stop_loss=98.0,
        take_profit=104.0,
        status=PaperOrderStatus.TAKEN_PROFIT,
        exit_price=107.5,
        realized_pnl=15.0,
        paper=False,
    )


def _seed(backend, *, open_orders=(), closed_orders=()) -> None:
    with backend._lock:
        for order in open_orders:
            backend._open[order.order_id] = order
        backend._closed.extend(closed_orders)


def test_summary_reads_balance_once_and_returns_all_fields() -> None:
    backend, transport = _make_backend(balance=1250.0, initial_balance=1000.0)
    order = _open_order()
    _seed(backend, open_orders=[order], closed_orders=[_closed_order()])

    summary = _TestnetService(backend).summary()

    assert summary.initial_balance == pytest.approx(1000.0)
    assert summary.current_balance == pytest.approx(1250.0)
    assert summary.open_positions == [order]
    assert summary.closed_count == 1
    assert summary.total_realized_pnl == pytest.approx(15.0)
    assert summary.open_pnl == pytest.approx(20.0)
    assert summary.equity == pytest.approx(1270.0)
    assert transport.balance_requests == 1


@pytest.mark.parametrize(
    ("override", "expected_initial"),
    [(None, 1300.0), (1000.0, 1000.0)],
)
def test_summary_preserves_initial_balance_override_semantics(
    override: float | None, expected_initial: float
) -> None:
    backend, transport = _make_backend(balance=1300.0, initial_balance=override)

    summary = _TestnetService(backend).summary()

    assert summary.current_balance == pytest.approx(1300.0)
    assert summary.initial_balance == pytest.approx(expected_initial)
    assert transport.balance_requests == 1


def test_summary_uses_one_local_state_lock_and_fetches_balance_outside_lock() -> None:
    backend, transport = _make_backend(balance=1250.0, initial_balance=1000.0)
    _seed(backend, open_orders=[_open_order()], closed_orders=[_closed_order()])
    probe = CountingLock(backend._lock)
    backend._lock = probe
    transport.lock_probe = probe

    summary = _TestnetService(backend).summary()

    assert summary.current_balance == pytest.approx(1250.0)
    assert summary.open_pnl == pytest.approx(20.0)
    assert transport.balance_requests == 1
    assert transport.lock_held_on_balance is False
    assert probe.entries == 1


def test_summary_open_positions_are_detached_from_live_backend_orders() -> None:
    backend, _ = _make_backend(balance=1250.0, initial_balance=1000.0)
    live = _open_order()
    _seed(backend, open_orders=[live])

    snapshot = _TestnetService(backend).summary().open_positions[0]

    assert snapshot is not live
    assert snapshot.notes is not live.notes
    assert snapshot.trade is not live.trade
    assert snapshot.trade.risk_reasons is not live.trade.risk_reasons

    live.mark_to_market(120.0)
    live.quantity = 9.0
    live.notes.append("changed")
    live.trade.risk_reasons.append("changed")

    assert snapshot.mark_price == pytest.approx(110.0)
    assert snapshot.quantity == pytest.approx(2.0)
    assert snapshot.notes == ["live-note"]
    assert snapshot.trade.risk_reasons == ["live-reason"]
    assert snapshot.unrealized_pnl_for(snapshot.mark_price) == pytest.approx(20.0)
