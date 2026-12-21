"""Focused tests for asynchronous TESTNET service initialization (C3).

The testnet backend is configured and reconciled over HTTP at first use.
Both steps must run off the Telegram event loop, and concurrent first
callers must share exactly one backend and one startup reconciliation.

Every test replaces ``create_testnet_backend`` and
``TestnetTradingService``, so no network, credentials or exchange state
file is touched.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import trader.exchange.backend as exchange_backend
from telegram_bot import handlers
from trader.exchange.errors import ExchangeConfigurationError


class _GatedBackend:
    """Backend whose startup reconciliation blocks until released."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.reconcile_calls = 0

    def startup_reconcile(self):
        self.reconcile_calls += 1
        self.started.set()
        if not self.release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("startup reconciliation gate was never released")
        return SimpleNamespace(adopted=[], untracked_symbols=[], unprotected=[])

    def block_new_entries(self, reason: str) -> None:  # pragma: no cover
        raise AssertionError(f"unexpected block_new_entries({reason!r})")


def _install_testnet(monkeypatch, backend):
    """Point the handlers module at the gated fake backend."""

    builds: list[SimpleNamespace] = []

    def _fake_service(built_backend):
        service = SimpleNamespace(backend=built_backend)
        builds.append(service)
        return service

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: True)
    monkeypatch.setattr(handlers, "_testnet_service", None)
    monkeypatch.setattr(
        exchange_backend,
        "create_testnet_backend",
        lambda **kwargs: backend,
    )
    monkeypatch.setattr(handlers, "TestnetTradingService", _fake_service)
    return builds


@pytest.mark.asyncio
async def test_event_loop_stays_responsive_during_gated_startup_reconciliation(
    monkeypatch,
):
    """A blocked startup reconciliation must not stall other work on the loop."""
    backend = _GatedBackend()
    _install_testnet(monkeypatch, backend)

    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    build_task = asyncio.create_task(handlers._aget_trading_service())
    ticker = asyncio.create_task(_tick())

    try:
        assert await asyncio.to_thread(backend.started.wait, 10), (
            "startup reconciliation never started"
        )
        assert not build_task.done()

        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the reconciliation
        # was still blocked inside the worker thread.
        assert ticks > before + 10
        assert not build_task.done()
    finally:
        backend.release.set()

    service = await build_task
    ticker.cancel()
    await asyncio.gather(ticker, return_exceptions=True)

    assert service.backend is backend
    assert backend.reconcile_calls == 1


@pytest.mark.asyncio
async def test_concurrent_first_use_builds_the_testnet_service_exactly_once(
    monkeypatch,
):
    """Eight first-time callers share one backend and one reconciliation."""
    backend = _GatedBackend()
    builds = _install_testnet(monkeypatch, backend)

    tasks = [
        asyncio.create_task(handlers._aget_trading_service()) for _ in range(8)
    ]

    try:
        assert await asyncio.to_thread(backend.started.wait, 10), (
            "startup reconciliation never started"
        )
        # Give every caller the chance to reach the accessor while the
        # first build is still in flight.
        await asyncio.sleep(0.05)
        assert all(not task.done() for task in tasks)
    finally:
        backend.release.set()

    services = await asyncio.gather(*tasks)

    assert backend.reconcile_calls == 1
    assert len(builds) == 1
    assert all(service is services[0] for service in services)
    assert services[0].backend is backend


@pytest.mark.asyncio
async def test_failed_testnet_init_stops_analyze_without_retrying_on_the_loop(
    monkeypatch,
):
    """A failed first build ends /analyze; the loop is never used to retry."""
    started = threading.Event()
    release = threading.Event()
    call_threads: list[str] = []

    def _failing_get() -> object:
        call_threads.append(threading.current_thread().name)
        started.set()
        if not release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("init gate was never released")
        raise ExchangeConfigurationError("missing testnet credentials")

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: True)
    monkeypatch.setattr(handlers, "_get_trading_service", _failing_get)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(
        handlers,
        "_get_paper_service",
        lambda: pytest.fail("a failed TESTNET init must never fall back to PAPER"),
    )
    monkeypatch.setattr(
        handlers,
        "run_analysis_pipeline",
        lambda *a, **k: pytest.fail(
            "the pipeline must not run after a failed TESTNET init"
        ),
    )

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC"]

    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    analyze_task = asyncio.create_task(handlers.analyze(update, context))
    ticker = asyncio.create_task(_tick())

    try:
        assert await asyncio.to_thread(started.wait, 10), (
            "testnet initialization never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the failing
        # initialization was still blocked inside the worker thread.
        assert ticks > before + 10
        assert not analyze_task.done()
    finally:
        release.set()
        ticker.cancel()

    await asyncio.gather(analyze_task, ticker, return_exceptions=True)

    # Exactly one build attempt, made off the event loop: the failure path
    # never retried initialization synchronously on the loop.
    assert len(call_threads) == 1
    assert call_threads[0] != threading.current_thread().name

    message = update.message.reply_text.await_args[0][0]
    assert "❌ TESTNET Initialization Failed" in message
    assert "No analysis was run and no order was placed." in message
    assert "missing testnet credentials" not in message


@pytest.mark.asyncio
async def test_paper_mode_still_returns_the_paper_service_directly(monkeypatch):
    """PAPER keeps its original synchronous path: no build, no worker thread."""
    paper_service = SimpleNamespace(mode="PAPER")

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: False)
    monkeypatch.setattr(
        handlers, "_get_paper_service", lambda: paper_service
    )
    monkeypatch.setattr(
        handlers,
        "_get_testnet_service",
        lambda: pytest.fail("PAPER mode must never build the testnet service"),
    )

    assert await handlers._aget_trading_service() is paper_service
