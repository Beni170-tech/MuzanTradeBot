"""Focused tests for the TESTNET last-rejection read offload (C7.1).

In TESTNET, the backend's ``last_rejection`` property takes the backend lock
shared with the position monitor. The /analyze handler must read it through
the existing ``_aget_service_read`` worker-thread path and pass the captured
reason to the formatter. PAPER must never read the TESTNET backend.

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
from trader.paper.analysis_service import AnalysisRun, AnalysisStatus


class _FakeBackend:
    """Backend whose ``last_rejection`` read records its thread and can block."""

    def __init__(self, *, reason: str | None = "duplicate_order", block: bool = False) -> None:
        self._reason = reason
        self._block = block
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads: list[str] = []

    @property
    def last_rejection(self):
        self.threads.append(threading.current_thread().name)
        if self._block:
            self.started.set()
            if not self.release.wait(10):
                raise AssertionError("the last_rejection read was never released")
        return self._reason


class _FakeTestnetService:
    """TESTNET service that only exposes the backend the handler reads."""

    execution_mode = "TESTNET"

    def __init__(self, backend: _FakeBackend) -> None:
        self.backend = backend


def _trade():
    return SimpleNamespace(
        symbol="BTC",
        price=100.0,
        trend="bullish",
        signal="BUY",
        confidence=80,
        decision="LONG",
        risk_verdict="APPROVED",
        approved=True,
        position_size=1.0,
        stop_loss=98.0,
        take_profit=104.0,
    )


def _update():
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=1),
        message=SimpleNamespace(reply_text=reply_text),
    )
    return update, reply_text


def _context():
    return SimpleNamespace(args=["BTC"])


def _install_testnet_analyze(monkeypatch, service, run: AnalysisRun) -> None:
    async def _aget_service():
        return service

    async def _pipeline(coin, **kwargs):
        return run

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "run_analysis_pipeline", _pipeline)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: True)


@pytest.mark.asyncio
async def test_testnet_not_placed_reason_is_read_off_loop_and_loop_stays_responsive(
    monkeypatch,
):
    backend = _FakeBackend(block=True)
    service = _FakeTestnetService(backend)
    run = AnalysisRun(AnalysisStatus.PAPER_NOT_PLACED, "BTC", trade=_trade())
    _install_testnet_analyze(monkeypatch, service, run)
    update, reply_text = _update()

    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(handlers.analyze(update, _context()))
    ticker = asyncio.create_task(_tick())

    try:
        assert await asyncio.to_thread(backend.started.wait, 10), (
            "the last_rejection read never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the property read
        # was still blocked inside its worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        backend.release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None

    message = reply_text.await_args.args[0]
    assert "TESTNET Order: NOT PLACED" in message
    assert "Reason: duplicate_order" in message
    assert "Check /positions before retrying." in message

    assert backend.threads
    assert len(set(backend.threads)) == 1
    assert backend.threads[0] != threading.current_thread().name


def test_formatter_uses_the_supplied_reason_without_reading_the_backend(
    monkeypatch,
):
    def _unexpected(*args, **kwargs):
        raise AssertionError("the formatter must not read the backend")

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: True)
    monkeypatch.setattr(handlers, "_get_trading_service", _unexpected)
    monkeypatch.setattr(handlers, "_testnet_rejection_reason", _unexpected)

    run = AnalysisRun(AnalysisStatus.PAPER_NOT_PLACED, "BTC", trade=_trade())

    message = handlers._format_analysis_message(run, "duplicate_order")
    assert "TESTNET Order: NOT PLACED" in message
    assert "Reason: duplicate_order" in message

    without_reason = handlers._format_analysis_message(run)
    assert "TESTNET Order: NOT PLACED" in without_reason
    assert "Reason:" not in without_reason


@pytest.mark.asyncio
async def test_paper_not_placed_never_reads_the_testnet_backend(monkeypatch):
    async def _unexpected_async():
        raise AssertionError("PAPER must not fetch the TESTNET service")

    async def _unexpected_read(*args, **kwargs):
        raise AssertionError("PAPER must not use the TESTNET offload read")

    def _unexpected(*args, **kwargs):
        raise AssertionError("PAPER must not read the TESTNET backend")

    async def _pipeline(coin, **kwargs):
        return AnalysisRun(
            AnalysisStatus.PAPER_NOT_PLACED, "BTC", trade=_trade()
        )

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: False)
    monkeypatch.setattr(handlers, "_aget_trading_service", _unexpected_async)
    monkeypatch.setattr(handlers, "_aget_service_read", _unexpected_read)
    monkeypatch.setattr(handlers, "_testnet_rejection_reason", _unexpected)
    monkeypatch.setattr(handlers, "run_analysis_pipeline", _pipeline)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)

    update, reply_text = _update()
    await handlers.analyze(update, _context())

    message = reply_text.await_args.args[0]
    assert "Paper Order: NOT PLACED" in message
    assert "No new paper position was opened" in message
    assert "Reason:" not in message
    assert "TESTNET" not in message
