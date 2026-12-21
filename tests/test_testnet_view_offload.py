"""Focused tests for offloading TESTNET view operations (C4, C5).

``/status``, ``/paper``, ``/stats`` and ``/report`` (C4) and ``/positions``
and ``/history`` (C5) read the account through the service. In TESTNET those
reads perform wallet-balance HTTP calls and take the backend lock shared with
the position monitor, so they must run in a worker thread. PAPER keeps its
original synchronous calls.

Every test replaces the trading-service accessor with a fake service, so no
network, credentials or state file is touched.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from journal.journal import JournalStatus
from telegram_bot import handlers
from trader.exchange.service import (
    TestnetTradingService as _TestnetTradingService,
)
from trader.paper.pause import PauseState
from trader.paper.summary import PaperAccountSummary


def _summary() -> PaperAccountSummary:
    """A minimal, empty account summary for message formatting."""
    return PaperAccountSummary(
        initial_balance=1000.0,
        current_balance=1000.0,
        open_positions=[],
        closed_count=0,
        total_realized_pnl=0.0,
        open_pnl=0.0,
        equity=1000.0,
    )


def _journal() -> JournalStatus:
    return JournalStatus(
        path=Path("logs/trade_journal.jsonl"),
        exists=False,
        size_bytes=0,
        rotated_files=0,
        last_write_at=None,
        last_error=None,
    )


def _update():
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=1),
        message=SimpleNamespace(reply_text=reply_text),
    )
    return update, reply_text


class _RecordingBackend:
    """Backend whose emergency-lock read records its calling thread."""

    def __init__(self, owner: "_BlockingTestnetService") -> None:
        self._owner = owner

    @property
    def entries_locked_reason(self) -> None:
        self._owner.read_threads.append(threading.current_thread().name)
        return None


class _BlockingTestnetService(_TestnetTradingService):
    """TESTNET service whose first read blocks until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.read_threads: list[str] = []
        self._backend = _RecordingBackend(self)

    def _block_first_read(self) -> None:
        self.read_threads.append(threading.current_thread().name)
        self.started.set()
        if not self.release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("view read gate was never released")

    def summary(self) -> PaperAccountSummary:
        self._block_first_read()
        return _summary()

    def open_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        return []

    def closed_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        return []


class _BlockingReadTestnetService(_TestnetTradingService):
    """TESTNET service whose chosen view read blocks until the test releases."""

    def __init__(self, block_on: str) -> None:
        self.block_on = block_on
        self.started = threading.Event()
        self.release = threading.Event()
        self.read_threads: list[str] = []

    def _read(self, name: str) -> None:
        self.read_threads.append(threading.current_thread().name)
        if name != self.block_on:
            return
        self.started.set()
        if not self.release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("view read gate was never released")

    def summary(self) -> PaperAccountSummary:
        self._read("summary")
        return _summary()

    def open_positions(self) -> list:
        self._read("open_positions")
        return []

    def closed_positions(self) -> list:
        self._read("closed_positions")
        return []


class _SynchronousPaperService:
    """PAPER service: no execution_mode, so reads stay on the caller."""

    def __init__(self) -> None:
        self.read_threads: list[str] = []

    def summary(self) -> PaperAccountSummary:
        self.read_threads.append(threading.current_thread().name)
        return _summary()

    def open_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        return []

    def closed_positions(self) -> list:
        self.read_threads.append(threading.current_thread().name)
        return []


def _install_service(monkeypatch, service, *, testnet: bool) -> None:
    """Point the handlers at one fake service without building anything."""

    async def _aget_service():
        return service

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: testnet)
    monkeypatch.setattr(handlers, "_monitor_status", lambda: "running")
    monkeypatch.setattr(handlers, "journal_status", _journal)
    monkeypatch.setattr(
        handlers, "_paper_pause_state", lambda: PauseState(paused=False)
    )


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
            "the service read never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the service read
        # was still blocked inside the worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        service.release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None


def _assert_off_loop(service) -> None:
    """Every recorded read ran in one worker thread, never the loop thread."""
    assert service.read_threads, "the view read nothing from the service"
    assert len(set(service.read_threads)) == 1
    assert service.read_threads[0] != threading.current_thread().name


@pytest.mark.asyncio
async def test_status_gathers_testnet_reads_in_one_worker_operation(
    monkeypatch,
):
    service = _BlockingTestnetService()
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.status_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert "Operational Status" in message
    assert "Balance: $1,000.00" in message
    assert "Open Positions: 0" in message
    assert "Closed Trades: 0" in message

    # Summary, lock state, open and closed reads all happened in the same
    # worker call, off the event loop.
    _assert_off_loop(service)
    assert len(service.read_threads) == 4


@pytest.mark.asyncio
async def test_paper_command_offloads_the_testnet_account_view(monkeypatch):
    service = _BlockingTestnetService()
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.paper_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert "Balance: $1000.00" in message
    assert "Open Positions: 0" in message
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_stats_offloads_the_testnet_stats_view(monkeypatch):
    service = _BlockingTestnetService()
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.stats_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert "Paper Trading Performance" in message
    assert "Balance: $1,000.00" in message
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_report_offloads_the_testnet_report_view(monkeypatch):
    service = _BlockingTestnetService()
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.report_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert "Paper Trading Report" in message
    assert "Balance: $1,000.00" in message
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_positions_offloads_the_testnet_open_positions_read(monkeypatch):
    service = _BlockingReadTestnetService("open_positions")
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.positions_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert message == "📭 No open testnet positions."
    _assert_off_loop(service)


@pytest.mark.asyncio
async def test_history_offloads_the_testnet_closed_positions_read(monkeypatch):
    service = _BlockingReadTestnetService("closed_positions")
    _install_service(monkeypatch, service, testnet=True)
    update, reply_text = _update()

    await _run_while_blocked(
        service, handlers.history_command(update, SimpleNamespace())
    )

    message = reply_text.await_args.args[0]
    assert message == "📭 No closed testnet trades yet."
    _assert_off_loop(service)


_HANDLERS = (
    handlers.status_command,
    handlers.paper_command,
    handlers.stats_command,
    handlers.report_command,
    handlers.positions_command,
    handlers.history_command,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", _HANDLERS)
async def test_paper_mode_reads_stay_synchronous(monkeypatch, command):
    """PAPER keeps its original path: every read on the event-loop thread."""
    service = _SynchronousPaperService()
    _install_service(monkeypatch, service, testnet=False)
    update, reply_text = _update()

    await command(update, SimpleNamespace())

    assert service.read_threads
    assert set(service.read_threads) == {threading.current_thread().name}
    assert reply_text.await_args.args[0]
