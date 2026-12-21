"""Concurrency tests for the testnet backend lock (TASK F10, stage 2).

The testnet position monitor reconciles on a worker thread while Telegram
commands place entries, close positions and set or clear the emergency stop.
These tests prove that those operations are serialised: a reconciliation can
never read the exchange or mutate the ledger while a close is in flight, and a
close cannot start while a reconciliation holds the backend.

Every exchange call goes through a fake transport, so no test needs
credentials or network access. The gates are events rather than sleeps, so a
failing assertion reports a real ordering problem instead of a slow machine.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
from config.settings import settings
from tests.test_exchange_execution_safety import (
    CREDS,
    RecordsTransport,
    _allow_eth_symbols,
    _live_position,
    _resting_protection,
    _trade,
)
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.state import ExchangeStateStore
from trader.exchange.service import TestnetTradingService as _TestnetService
from trader.paper.order import PaperOrderStatus


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class GatedClient(BinanceFuturesTestnetClient):
    """Client whose first position read or close submission can be paused.

    A gate is entered from the worker thread under test, which lets the test
    hold one backend operation inside the exchange call and then try to start
    the competing operation from another thread.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gate_positions = False
        self.gate_closes = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.position_reads = 0
        self.close_submissions = 0

    def get_positions(self, symbol: str | None = None):
        self.position_reads += 1
        if self.gate_positions and self.position_reads == 1:
            self.entered.set()
            self.release.wait(5.0)
        return super().get_positions(symbol)

    def submit_market_order(self, request):
        if request.reduce_only:
            self.close_submissions += 1
            if self.gate_closes:
                self.entered.set()
                self.release.wait(5.0)
        return super().submit_market_order(request)


@pytest.fixture
def concurrent(tmp_path):
    """A real backend with a gated fake transport and a temp state file."""
    transport = RecordsTransport()
    client = GatedClient(CREDS, transport=transport, clock=lambda: 1_700_000_000.0)
    store = ExchangeStateStore(tmp_path / "exchange_state.json")
    backend = BinanceFuturesTestnetBackend(
        client, state_store=store, initial_balance=1000.0
    )
    return SimpleNamespace(
        backend=backend,
        client=client,
        transport=transport,
        store=store,
        path=tmp_path,
    )


def _run(target):
    """Run ``target`` on a daemon thread, recording its result or error."""
    box: dict[str, object] = {}

    def wrapper() -> None:
        try:
            box["result"] = target()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            box["error"] = exc

    thread = threading.Thread(target=wrapper, daemon=True)
    thread.start()
    return thread, box


def _join(thread: threading.Thread) -> None:
    thread.join(5.0)
    assert not thread.is_alive(), "the backend operation never returned"


# ---------------------------------------------------------------------------
# Close vs reconciliation
# ---------------------------------------------------------------------------


def test_reconciliation_cannot_touch_the_exchange_while_a_close_is_in_flight(
    concurrent,
):
    backend, client = concurrent.backend, concurrent.client
    order = backend.place_order(_trade())
    assert order is not None
    reads_before = client.position_reads

    # Hold the close inside its exchange submission.
    client.gate_closes = True
    closer, close_box = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    assert client.entered.wait(5.0), "the close never reached the exchange"

    reconciler, reconcile_box = _run(backend.reconcile_positions)
    time.sleep(0.2)

    # The reconciliation is serialised behind the close: it neither reads the
    # exchange nor finishes while the close is unconfirmed.
    assert reconciler.is_alive(), "reconciliation finished inside a close"
    assert client.position_reads == reads_before, (
        "reconciliation read exchange positions while a close was in flight"
    )

    client.release.set()
    _join(closer)
    _join(reconciler)

    assert "error" not in close_box and "error" not in reconcile_box
    # Exactly one closed record: the reconciliation did not double-apply it.
    assert backend.get_open_positions() == ()
    assert len(backend.get_closed_positions()) == 1
    assert client.close_submissions == 1


def test_close_cannot_start_while_a_reconciliation_is_in_flight(concurrent):
    backend, client, transport = (
        concurrent.backend,
        concurrent.client,
        concurrent.transport,
    )
    order = backend.place_order(_trade())
    assert order is not None
    # Keep the position matched so the close is allowed after the reconcile.
    transport.positions = [_live_position(amount="2")]
    record = backend.protection_for(order)
    assert record is not None
    _resting_protection(concurrent, record)

    client.gate_positions = True
    reconciler, reconcile_box = _run(backend.reconcile_positions)
    assert client.entered.wait(5.0), "the reconciliation never read the exchange"

    closes_before = client.close_submissions
    closer, close_box = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    time.sleep(0.2)

    assert closer.is_alive(), "the close finished inside a reconciliation"
    assert client.close_submissions == closes_before, (
        "a close order was sent while reconciliation held the backend"
    )

    client.release.set()
    _join(reconciler)
    _join(closer)

    assert "error" not in reconcile_box and "error" not in close_box
    assert client.close_submissions == closes_before + 1


def test_two_threads_cannot_close_the_same_position_twice(concurrent):
    backend, client = concurrent.backend, concurrent.client
    order = backend.place_order(_trade())
    assert order is not None

    first, first_box = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    second, second_box = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    _join(first)
    _join(second)

    assert client.close_submissions == 1, "the position was closed twice"
    assert len(backend.get_closed_positions()) == 1
    errors = [box.get("error") for box in (first_box, second_box)]
    assert sum(isinstance(error, ValueError) for error in errors) == 1


# ---------------------------------------------------------------------------
# Entry and reconciliation
# ---------------------------------------------------------------------------


def test_place_order_waits_for_an_in_flight_reconciliation(concurrent):
    backend, client, transport = (
        concurrent.backend,
        concurrent.client,
        concurrent.transport,
    )
    client.gate_positions = True
    reconciler, reconcile_box = _run(backend.reconcile_positions)
    assert client.entered.wait(5.0)

    orders_before = len(transport.market_orders)
    entry, entry_box = _run(lambda: backend.place_order(_trade()))
    time.sleep(0.2)

    assert entry.is_alive(), "an entry ran inside a reconciliation"
    assert len(transport.market_orders) == orders_before, (
        "an entry order was sent while reconciliation held the backend"
    )

    client.release.set()
    _join(reconciler)
    _join(entry)

    assert "error" not in reconcile_box and "error" not in entry_box
    assert entry_box["result"] is not None
    assert len(transport.market_orders) == orders_before + 1


# ---------------------------------------------------------------------------
# Emergency stop and persistence
# ---------------------------------------------------------------------------


def test_emergency_stop_waits_for_an_in_flight_close_and_is_persisted(concurrent):
    backend, client = concurrent.backend, concurrent.client
    order = backend.place_order(_trade())
    assert order is not None

    client.gate_closes = True
    closer, _ = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    assert client.entered.wait(5.0)

    stopper, stop_box = _run(backend.emergency_stop)
    time.sleep(0.2)
    assert stopper.is_alive(), "the emergency stop overtook an in-flight close"

    client.release.set()
    _join(closer)
    _join(stopper)

    assert "error" not in stop_box
    assert backend.entries_locked_reason == "operator_emergency_stop"
    saved = json.loads(concurrent.store.path.read_text(encoding="utf-8"))
    assert saved["entries_locked_reason"] == "operator_emergency_stop"
    # The lock never stopped the close it waited for: it was recorded once.
    assert len(backend.get_closed_positions()) == 1


def test_startup_reconcile_reenters_the_lock_without_deadlocking(concurrent):
    backend = concurrent.backend
    order = backend.place_order(_trade())
    assert order is not None
    concurrent.transport.positions = [_live_position(amount="2")]
    record = backend.protection_for(order)
    assert record is not None
    _resting_protection(concurrent, record)

    worker, box = _run(backend.startup_reconcile)

    _join(worker)
    assert "error" not in box
    assert box["result"] is not None


# ---------------------------------------------------------------------------
# Emergency lock precedence (regression, TASK F10 stage 2)
# ---------------------------------------------------------------------------


def test_emergency_lock_is_checked_before_guardian_mode(concurrent):
    """A stop must refuse even when Guardian Mode is misconfigured open."""
    client = concurrent.client
    backend = BinanceFuturesTestnetBackend(
        client,
        guardian_mode=False,
        state_store=concurrent.store,
        initial_balance=1000.0,
    )
    backend.emergency_stop("operator_emergency_stop")

    assert backend.place_order(_trade()) is None
    assert backend.last_rejection == "operator_emergency_stop"
    assert concurrent.transport.market_orders == []

    # Without the stop the Guardian gate is the one that refuses, which is
    # what proves the ordering rather than an always-refusing backend.
    backend.clear_emergency_stop()
    assert backend.place_order(_trade()) is None
    assert backend.last_rejection == "guardian_mode_required"


# ---------------------------------------------------------------------------
# Mark recording (regression, TASK F10 stage 2 item C2)
# ---------------------------------------------------------------------------


def test_record_mark_marks_only_unmarked_positions_for_the_symbol(concurrent):
    """The mark is scoped to the symbol, and an existing mark is kept."""
    backend = concurrent.backend
    _allow_eth_symbols(concurrent)
    btc = backend.place_order(_trade())
    eth = backend.place_order(_trade(symbol="ETH"))
    assert btc is not None and eth is not None

    assert backend.record_mark("btc", 105.0) is True
    assert btc.mark_price == pytest.approx(105.0)
    assert eth.mark_price is None, "a mark leaked to another symbol"
    # The existing policy is preserved: a later quote does not overwrite it.
    assert backend.record_mark("BTC", 106.0) is False
    assert btc.mark_price == pytest.approx(105.0)

    assert backend.record_mark("ETH", 110.0) is True
    assert eth.mark_price == pytest.approx(110.0)
    assert btc.mark_price == pytest.approx(105.0)

    # Marks stay in memory only: a reload rebuilds positions without them.
    reloaded = BinanceFuturesTestnetBackend(
        concurrent.client, state_store=concurrent.store, initial_balance=1000.0
    )
    assert reloaded.get_open_positions_by_symbol("BTC")[0].mark_price is None


def test_record_mark_cannot_touch_a_position_while_a_close_is_in_flight(
    concurrent,
):
    """A mark is serialised with a close, so it never lands on a closing position."""
    backend, client = concurrent.backend, concurrent.client
    order = backend.place_order(_trade())
    assert order is not None

    client.gate_closes = True
    closer, close_box = _run(
        lambda: backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    )
    assert client.entered.wait(5.0), "the close never reached the exchange"

    marker, mark_box = _run(lambda: backend.record_mark("BTC", 105.0))
    time.sleep(0.2)

    assert marker.is_alive(), "record_mark ran inside an in-flight close"
    assert order.mark_price is None, (
        "a mark was recorded while the position was being closed"
    )

    client.release.set()
    _join(closer)
    _join(marker)

    assert "error" not in close_box and "error" not in mark_box
    # The position was closed before the mark could be applied, so the
    # backend finds nothing to mark and leaves the closed record alone.
    assert mark_box["result"] is False
    assert order.mark_price is None
    assert backend.get_open_positions() == ()
    assert len(backend.get_closed_positions()) == 1


def test_reconcile_for_analysis_records_the_mark_through_the_backend(
    concurrent,
):
    """The analysis path marks the position without touching its protection."""
    backend, transport = concurrent.backend, concurrent.transport
    order = backend.place_order(_trade())
    assert order is not None
    transport.positions = [_live_position(amount="2")]
    record = backend.protection_for(order)
    assert record is not None
    _resting_protection(concurrent, record)

    orders_before = len(transport.market_orders)
    stop_before = order.stop_loss
    risk_before = order.initial_risk_distance

    service = _TestnetService(backend)
    service.reconcile_for_analysis("BTC", 105.0)

    assert order.mark_price == pytest.approx(105.0)
    assert order.unrealized_pnl == pytest.approx(10.0)
    assert order.stop_loss == stop_before
    assert order.initial_risk_distance == risk_before
    assert len(transport.market_orders) == orders_before


# ---------------------------------------------------------------------------
# The Telegram event loop never performs the serialised exchange work
# ---------------------------------------------------------------------------


def _set_mode(monkeypatch, mode: str) -> None:
    testnet = mode == "TESTNET"
    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", mode)
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", not testnet)


@pytest.fixture(autouse=True)
def _reset_command_rate_limit():
    handlers.reset_rate_limit_state()
    yield
    handlers.reset_rate_limit_state()


def _update() -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    return update


def test_emergency_stop_command_persists_off_the_event_loop(monkeypatch, concurrent):
    _set_mode(monkeypatch, "TESTNET")
    service = _TestnetService(concurrent.backend)
    seen: dict[str, object] = {}
    original = service.emergency_stop

    def record(reason: str = "operator_emergency_stop") -> None:
        seen["thread"] = threading.current_thread()
        original(reason)

    monkeypatch.setattr(service, "emergency_stop", record)
    monkeypatch.setattr(handlers, "_testnet_service", service)

    update = _update()
    asyncio.run(handlers.emergency_stop_command(update, MagicMock()))

    assert seen["thread"] is not threading.main_thread()
    assert concurrent.backend.entries_locked_reason == "operator_emergency_stop"


def test_close_command_offloads_the_testnet_close(monkeypatch, concurrent):
    _set_mode(monkeypatch, "TESTNET")
    service = _TestnetService(concurrent.backend)
    monkeypatch.setattr(handlers, "_testnet_service", service)

    seen: dict[str, object] = {}

    def fake_close(*args, **kwargs):
        seen["thread"] = threading.current_thread()
        return None

    selection = SimpleNamespace(
        status=SimpleNamespace(), target=SimpleNamespace(order_id="BINANCE-1")
    )
    monkeypatch.setattr(
        handlers, "select_close_target", lambda selected_service, request: selection
    )
    monkeypatch.setattr(handlers, "execute_close", fake_close)

    update = _update()
    context = MagicMock()
    context.args = ["BTC", "104"]
    asyncio.run(handlers.close_command(update, context))

    assert "Close Rejected" in update.message.reply_text.await_args[0][0]
    assert seen["thread"] is not threading.main_thread()
