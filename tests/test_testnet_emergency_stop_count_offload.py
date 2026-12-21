"""Focused tests for the TESTNET /emergency_stop count offload (C6.4).

In TESTNET, the open-position count reads ``service.open_positions()``,
which takes the backend lock shared with the position monitor. That read
must run in a worker thread after the (already offloaded) stop write, so
the Telegram event loop stays responsive.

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
from trader.exchange.errors import ExchangeError, ExchangeStateError
from trader.exchange.service import (
    TestnetTradingService as _TestnetTradingService,
)


class _FakeBackend:
    """Backend whose only handler-used call is symbol mapping."""

    def to_exchange_symbol(self, symbol: str) -> str:
        return f"{symbol.upper()}USDT"


class _FakeTestnetService(_TestnetTradingService):
    """TESTNET service whose stop write and count read record their thread."""

    def __init__(self, positions, *, block: bool = False, stop_error=None) -> None:
        super().__init__(_FakeBackend())
        self._positions = list(positions)
        self._block = block
        self._stop_error = stop_error
        self.started = threading.Event()
        self.release = threading.Event()
        self.stop_threads: list[str] = []
        self.read_threads: list[str] = []
        self.stop_reasons: list[str] = []

    def emergency_stop(self, reason: str = "operator_emergency_stop") -> None:
        self.stop_threads.append(threading.current_thread().name)
        if self._stop_error is not None:
            raise self._stop_error
        self.stop_reasons.append(reason)

    def open_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        self.started.set()
        if self._block and not self.release.wait(10):
            raise AssertionError("the open-position count read was never released")
        return list(self._positions)


class _FakePaperService:
    """PAPER service that records any call the handler must not make."""

    def __init__(self) -> None:
        self.stop_calls = 0
        self.read_calls = 0

    def emergency_stop(self, reason: str = "operator_emergency_stop") -> None:
        self.stop_calls += 1

    def open_positions(self) -> list:
        self.read_calls += 1
        return []


def _update():
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=1),
        message=SimpleNamespace(reply_text=reply_text),
    )
    return update, reply_text


def _context():
    return SimpleNamespace(args=[])


def _install_service(monkeypatch, service, *, testnet: bool):
    """Point the handlers at one fake service without building anything."""
    fetched = {"called": False}

    async def _aget_service():
        fetched["called"] = True
        return service

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: testnet)
    return fetched


@pytest.mark.asyncio
async def test_testnet_open_position_count_offloads_and_loop_stays_responsive(
    monkeypatch,
):
    service = _FakeTestnetService([object(), object()], block=True)
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(handlers.emergency_stop_command(update, _context()))
    ticker = asyncio.create_task(_tick())

    try:
        assert await asyncio.to_thread(service.started.wait, 10), (
            "the open-position count read never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the count read was
        # still blocked inside the worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        service.release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None

    message = reply_text.await_args.args[0]
    assert "EMERGENCY STOP ENGAGED" in message
    assert "Open positions: 2" in message
    assert "No order was sent" in message

    assert service.stop_reasons == ["operator_emergency_stop"]
    assert service.stop_threads
    assert service.stop_threads[0] != threading.current_thread().name

    assert service.read_threads
    assert len(set(service.read_threads)) == 1
    assert service.read_threads[0] != threading.current_thread().name


@pytest.mark.asyncio
async def test_testnet_zero_open_positions_is_reported(monkeypatch):
    service = _FakeTestnetService([])
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await handlers.emergency_stop_command(update, _context())

    message = reply_text.await_args.args[0]
    assert "Open positions: 0" in message
    assert service.stop_reasons == ["operator_emergency_stop"]
    assert service.read_threads
    assert len(set(service.read_threads)) == 1
    assert service.read_threads[0] != threading.current_thread().name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            ExchangeStateError("disk unavailable"),
            "Emergency stop could NOT be saved to disk",
        ),
        (
            ExchangeError("exchange down"),
            "❌ Emergency stop could not be applied.",
        ),
    ],
)
async def test_testnet_position_count_is_not_read_when_the_stop_fails(
    monkeypatch, error, expected
):
    service = _FakeTestnetService([object()], stop_error=error)
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await handlers.emergency_stop_command(update, _context())

    message = reply_text.await_args.args[0]
    assert expected in message
    assert "No order was sent" in message
    assert service.read_threads == []


@pytest.mark.asyncio
async def test_paper_mode_never_reads_positions(monkeypatch):
    service = _FakePaperService()
    fetched = _install_service(monkeypatch, service, testnet=False)
    update, reply_text = _update()

    await handlers.emergency_stop_command(update, _context())

    message = reply_text.await_args.args[0]
    assert "TESTNET only" in message
    assert fetched["called"] is False
    assert service.stop_calls == 0
    assert service.read_calls == 0
