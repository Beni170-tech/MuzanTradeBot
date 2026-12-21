"""Focused tests for the TESTNET /close target-selection offload (C6.3).

In TESTNET, ``select_close_target`` reads ``service.open_positions()``,
which takes the backend lock shared with the position monitor. That
selection must run in a worker thread so the Telegram event loop stays
responsive. PAPER keeps its original synchronous call.

Every test injects fakes, so no network, credentials, orders or state file
is touched.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from telegram_bot import handlers
from trader.exchange.service import (
    TestnetTradingService as _TestnetTradingService,
)
from trader.paper.read_model import CloseResult


class _FakeBackend:
    """Backend whose only handler-used call is symbol mapping."""

    def to_exchange_symbol(self, symbol: str) -> str:
        return f"{symbol.upper()}USDT"


def _position(symbol: str, order_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        order_id=order_id,
        side=SimpleNamespace(value="LONG"),
        entry_price=100.0,
        quantity=1.0,
        stop_loss=90.0,
        take_profit=120.0,
    )


class _FakeTestnetService(_TestnetTradingService):
    """TESTNET service whose open-position read records its thread."""

    def __init__(self, positions, *, block: bool = False) -> None:
        super().__init__(_FakeBackend())
        self._positions = list(positions)
        self._block = block
        self.started = threading.Event()
        self.release = threading.Event()
        self.read_threads: list[str] = []
        self.close_threads: list[str] = []

    def open_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        self.started.set()
        if self._block and not self.release.wait(10):
            raise AssertionError("close selection read was never released")
        return list(self._positions)

    def close_position_by_id(self, order_id, exit_price, status):
        self.close_threads.append(threading.current_thread().name)
        return SimpleNamespace(
            symbol="BTCUSDT",
            order_id=order_id,
            side=SimpleNamespace(value="LONG"),
            exit_price=exit_price,
            realized_pnl=10.0,
        )

    def summary(self) -> SimpleNamespace:
        return SimpleNamespace(current_balance=1234.56)


class _FakePaperService:
    """PAPER service: no execution_mode, so reads stay on the caller."""

    def __init__(self, positions) -> None:
        self._positions = list(positions)
        self.read_threads: list[str] = []

    def open_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        return list(self._positions)


def _update():
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=1),
        message=SimpleNamespace(reply_text=reply_text),
    )
    return update, reply_text


def _context(args):
    return SimpleNamespace(args=args)


def _install_service(monkeypatch, service, *, testnet: bool) -> None:
    """Point the handlers at one fake service without building anything."""

    async def _aget_service():
        return service

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: testnet)


async def _run_while_blocked(service, handler):
    """Run one handler and prove the loop stayed responsive while blocked."""

    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(handler)
    ticker = asyncio.create_task(_tick())

    try:
        assert await asyncio.to_thread(service.started.wait, 10), (
            "the close-selection read never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the selection
        # read was still blocked inside the worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        service.release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None


def _assert_off_loop(service) -> None:
    """Every recorded selection read ran off the event-loop thread."""
    assert service.read_threads, "no open-position read reached the service"
    assert len(set(service.read_threads)) == 1
    assert service.read_threads[0] != threading.current_thread().name


@pytest.mark.asyncio
async def test_testnet_selection_offloads_and_close_stays_off_loop(
    monkeypatch,
):
    position = _position("BTCUSDT", "BTC-1")
    service = _FakeTestnetService([position], block=True)
    _install_service(monkeypatch, service, testnet=True)
    close_threads: list[str] = []

    def _close_wrapper(*args, **kwargs):
        close_threads.append(threading.current_thread().name)
        return CloseResult(
            order=SimpleNamespace(
                symbol="BTCUSDT",
                order_id="BTC-1",
                side=SimpleNamespace(value="LONG"),
                exit_price=110.0,
                realized_pnl=10.0,
            ),
            new_balance=1234.56,
            persisted=True,
        )

    monkeypatch.setattr(handlers, "execute_close", _close_wrapper)
    update, reply_text = _update()

    await _run_while_blocked(
        service,
        handlers.close_command(update, _context(["BTC", "110"])),
    )

    message = reply_text.await_args.args[0]
    assert "✅ TESTNET Position Closed and Saved" in message
    assert "Symbol: BTCUSDT" in message
    assert "Order ID: BTC-1" in message
    assert "Updated Balance: $1234.56" in message

    _assert_off_loop(service)
    assert close_threads
    assert close_threads[0] != threading.current_thread().name


@pytest.mark.asyncio
async def test_testnet_no_position_reply_is_preserved(monkeypatch):
    service = _FakeTestnetService([])
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await handlers.close_command(update, _context(["BTC", "110"]))

    assert (
        reply_text.await_args.args[0]
        == "❌ No open testnet position found for BTCUSDT."
    )
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_testnet_ambiguous_reply_is_preserved(monkeypatch):
    service = _FakeTestnetService(
        [_position("BTCUSDT", "BTC-1"), _position("BTCUSDT", "BTC-2")]
    )
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await handlers.close_command(update, _context(["BTC", "110"]))

    message = reply_text.await_args.args[0]
    assert "⚠️ Multiple open positions for BTCUSDT — nothing was closed." in message
    assert "BTC-1" in message
    assert "BTC-2" in message
    assert "/close BTCUSDT 110 <ORDER_ID>" in message
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_testnet_id_not_found_reply_is_preserved(monkeypatch):
    service = _FakeTestnetService([_position("BTCUSDT", "BTC-1")])
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await handlers.close_command(update, _context(["BTC", "110", "WRONG"]))

    message = reply_text.await_args.args[0]
    assert "❌ No open BTCUSDT position with ID 'WRONG' — nothing was closed." in message
    assert "BTC-1" in message
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_paper_selection_stays_on_the_event_loop(monkeypatch):
    service = _FakePaperService([_position("BTC", "BTC-1")])
    _install_service(monkeypatch, service, testnet=False)
    update, reply_text = _update()

    # A rejected close result keeps any state write out of this test.
    monkeypatch.setattr(handlers, "execute_close", lambda *a, **k: None)

    await handlers.close_command(update, _context(["BTC", "110"]))

    assert "❌ Close Rejected — nothing was closed or changed." in (
        reply_text.await_args.args[0]
    )
    assert service.read_threads
    assert set(service.read_threads) == {threading.current_thread().name}
