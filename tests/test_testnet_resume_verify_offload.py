"""Focused tests for the TESTNET /resume verification offload (C6.5).

In TESTNET, /resume reads the emergency lock snapshot and the post-reconcile
account checks under the backend lock. Those reads must run in worker
threads so the Telegram event loop stays responsive. PAPER /resume never
reaches this code.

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
from trader.exchange.errors import EmergencyStopChangedError


class _FakeBackend:
    """Backend with only the reads and writes /resume uses.

    The two separate properties are traps: the handler must use the atomic
    ``emergency_lock_snapshot`` method instead.
    """

    def __init__(
        self,
        *,
        reason: str | None = "operator_emergency_stop",
        epoch: int = 1,
        block_snapshot: bool = False,
        block_positions: bool = False,
    ) -> None:
        self._reason = reason
        self._epoch = epoch
        self.open: list = []
        self.unresolved: tuple = ()
        self.blocks: dict = {}
        self.report = SimpleNamespace(
            unprotected=(),
            quantity_mismatches=(),
            untracked_positions=(),
            untracked_symbols=(),
        )
        self._block_snapshot = block_snapshot
        self._block_positions = block_positions
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads: dict[str, list[str]] = {}

    def _record(self, name: str) -> None:
        self.threads.setdefault(name, []).append(threading.current_thread().name)

    @property
    def entries_locked_reason(self):
        raise AssertionError("the handler read the lock reason separately")

    @property
    def lock_epoch(self):
        raise AssertionError("the handler read the lock epoch separately")

    def emergency_lock_snapshot(self):
        self._record("snapshot")
        if self._block_snapshot:
            self.started.set()
            if not self.release.wait(10):
                raise AssertionError("the lock snapshot was never released")
        return self._reason, self._epoch

    def reconcile_positions(self):
        self._record("reconcile")
        return self.report

    def get_open_positions(self):
        self._record("open_positions")
        if self._block_positions:
            self.started.set()
            if not self.release.wait(10):
                raise AssertionError("the position read was never released")
        return tuple(self.open)

    def unresolved_submissions(self):
        self._record("unresolved_submissions")
        return self.unresolved

    @property
    def symbol_entry_blocks(self):
        self._record("symbol_entry_blocks")
        return dict(self.blocks)


class _FakeTestnetService:
    execution_mode = "TESTNET"

    def __init__(self, backend: _FakeBackend) -> None:
        self.backend = backend
        self.clear_epochs: list[int | None] = []
        self.clear_threads: list[str] = []

    def clear_emergency_stop(self, expected_epoch: int | None = None) -> None:
        self.clear_threads.append(threading.current_thread().name)
        self.clear_epochs.append(expected_epoch)
        if expected_epoch is not None and expected_epoch != self.backend._epoch:
            raise EmergencyStopChangedError(
                "A newer emergency stop was engaged while resuming."
            )
        self.backend._reason = None


class _FakePaperService:
    execution_mode = "PAPER"


def _update():
    reply_text = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=1),
        message=SimpleNamespace(reply_text=reply_text),
    )
    return update, reply_text


def _context():
    return SimpleNamespace(args=[])


def _install(monkeypatch, tmp_path, service):
    async def _aget_service():
        return service

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: True)
    monkeypatch.setattr(handlers, "PAUSE_STATE_PATH", tmp_path / "pause.json")


async def _run_blocked(command_task, backend, ticks):
    assert await asyncio.to_thread(backend.started.wait, 10), (
        "the blocking read never started"
    )
    before = ticks[0]
    await asyncio.sleep(0.05)
    assert ticks[0] > before + 10
    assert not command_task.done()
    backend.release.set()


@pytest.mark.asyncio
async def test_blocking_verification_read_stays_off_loop_and_keeps_refusal(
    monkeypatch, tmp_path
):
    backend = _FakeBackend(block_positions=True)
    backend.open = [object()]
    service = _FakeTestnetService(backend)
    _install(monkeypatch, tmp_path, service)
    update, reply_text = _update()

    ticks = [0]

    async def _tick() -> None:
        while True:
            ticks[0] += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(handlers.resume_command(update, _context()))
    ticker = asyncio.create_task(_tick())
    try:
        await _run_blocked(task, backend, ticks)
    finally:
        ticker.cancel()
    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None

    text = reply_text.await_args.args[0]
    assert "Resume refused" in text
    assert "open positions remain (use /closeall)" in text
    assert "The emergency stop stays in place. No order was sent." in text

    assert backend._reason == "operator_emergency_stop"
    assert service.clear_epochs == []
    assert backend.threads["open_positions"]
    assert all(
        name != threading.current_thread().name
        for name in backend.threads["open_positions"]
    )


@pytest.mark.asyncio
async def test_clean_resume_offloads_every_read_and_keeps_the_captured_epoch(
    monkeypatch, tmp_path
):
    backend = _FakeBackend(epoch=7)
    service = _FakeTestnetService(backend)
    _install(monkeypatch, tmp_path, service)
    update, reply_text = _update()

    await handlers.resume_command(update, _context())

    text = reply_text.await_args.args[0]
    assert "trading resumed" in text
    assert backend._reason is None
    assert service.clear_epochs == [7]

    main = threading.current_thread().name
    snapshot_threads = backend.threads["snapshot"]
    assert len(set(snapshot_threads)) == 1
    assert snapshot_threads[0] != main
    assert service.clear_threads[0] != main
    for name in (
        "reconcile",
        "open_positions",
        "unresolved_submissions",
        "symbol_entry_blocks",
    ):
        names = backend.threads[name]
        assert names
        assert all(thread != main for thread in names)


@pytest.mark.asyncio
async def test_blocking_lock_snapshot_stays_off_the_loop(monkeypatch, tmp_path):
    backend = _FakeBackend(block_snapshot=True)
    service = _FakeTestnetService(backend)
    _install(monkeypatch, tmp_path, service)
    update, reply_text = _update()

    ticks = [0]

    async def _tick() -> None:
        while True:
            ticks[0] += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(handlers.resume_command(update, _context()))
    ticker = asyncio.create_task(_tick())
    try:
        await _run_blocked(task, backend, ticks)
    finally:
        ticker.cancel()
    await asyncio.gather(task, ticker, return_exceptions=True)
    assert task.exception() is None

    text = reply_text.await_args.args[0]
    assert "trading resumed" in text
    assert backend.threads["snapshot"]
    assert (
        backend.threads["snapshot"][0] != threading.current_thread().name
    )
    assert service.clear_epochs == [1]


@pytest.mark.asyncio
async def test_epoch_guard_still_rejects_a_newer_stop(monkeypatch, tmp_path):
    backend = _FakeBackend(reason="operator_emergency_stop", epoch=1)
    service = _FakeTestnetService(backend)
    _install(monkeypatch, tmp_path, service)
    update, reply_text = _update()

    original_reconcile = backend.reconcile_positions

    def _re_stop():
        backend._reason = "second_operator_emergency_stop"
        backend._epoch += 1
        return original_reconcile()

    backend.reconcile_positions = _re_stop

    await handlers.resume_command(update, _context())

    text = reply_text.await_args.args[0]
    assert "Resume refused" in text
    assert "stop changed" in text
    assert "A newer stop was engaged" in text
    assert backend._reason == "second_operator_emergency_stop"
    assert backend._epoch == 2
    assert service.clear_epochs == [1]


@pytest.mark.asyncio
async def test_paper_resume_never_calls_the_testnet_verification(
    monkeypatch, tmp_path
):
    async def _aget_service():
        raise AssertionError("PAPER /resume must not fetch the trading service")

    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: False)
    monkeypatch.setattr(handlers, "PAUSE_STATE_PATH", tmp_path / "pause.json")

    def _unexpected(*args, **kwargs):
        raise AssertionError("PAPER /resume must not run TESTNET verification")

    monkeypatch.setattr(handlers, "_emergency_lock_snapshot", _unexpected)
    monkeypatch.setattr(handlers, "_resume_problems", _unexpected)

    update, reply_text = _update()
    await handlers.resume_command(update, _context())

    text = reply_text.await_args.args[0]
    assert "trading resumed" in text
    assert (tmp_path / "pause.json").exists()
