"""Focused tests for the TESTNET sizing-policy offload (C6.1).

In TESTNET, the sizing policy is resolved from the exchange wallet equity,
which is a wallet-balance HTTP call. That resolution must run in a worker
thread so the Telegram event loop stays responsive. PAPER keeps its
original synchronous call on the event loop.

Every test injects fakes, so no network, credentials or state file is
touched.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from strategy.parameters import DEFAULT_STRATEGY_PARAMETERS
from telegram_bot import handlers
from trader.paper.analysis_service import AnalysisStatus, run_analysis_pipeline


def _noop_async(*args, **kwargs):
    async def _inner():
        return None

    return _inner()


def _trade():
    return SimpleNamespace(
        symbol="BTC",
        price=100.0,
        decision="BUY",
        risk_verdict="APPROVED",
        approved=True,
    )


def _pipeline_kwargs(*, resolve, off_loop_marker=...):
    """Build one pipeline call; ``off_loop_marker`` omitted keeps default."""
    kwargs = dict(
        strategy=DEFAULT_STRATEGY_PARAMETERS,
        paper_trading_enabled=False,
        analyze_coin=lambda coin, parameters=None: {"symbol": "BTC"},
        current_quote=lambda symbol: 100.0,
        make_decision=lambda result, parameters=None: object(),
        paper_mark_block=lambda: None,
        resolve_trading_policy=resolve,
        validate_trade=lambda decision, result, profile: object(),
        build_trade=lambda result, verdict, profile: _trade(),
        log_trade=lambda symbol, decision, verdict: True,
        paper_service_factory=lambda: pytest.fail(
            "no trading service may be built for a non-paper pipeline run"
        ),
        paper_pause_state=lambda: SimpleNamespace(paused=False),
        before_analysis_paper_check=lambda *a, **k: None,
        apply_trailing_stop=lambda *a, **k: None,
        evaluate_entry_gates=lambda *a, **k: SimpleNamespace(allowed=True),
        state_path=Path("unused-paper-state.json"),
        dispatch_alert=_noop_async,
        dispatch_entry_gate_alerts=_noop_async,
        portfolio_risk_limit=0.0,
        portfolio_exposure_limit=0.0,
        daily_loss_limit=0.0,
        max_open_positions=0,
        max_positions_per_symbol=0,
        max_exposure_per_symbol=0.0,
    )
    if off_loop_marker is not ...:
        kwargs["policy_off_loop"] = off_loop_marker
    return kwargs


async def _run_while_blocked(*, started, release, task):
    """Prove the event loop kept running while ``task`` was blocked."""
    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker = asyncio.create_task(_tick())
    try:
        assert await asyncio.to_thread(started.wait, 10), (
            "policy resolution never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the resolver was
        # still blocked inside its worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)


@pytest.mark.asyncio
async def test_testnet_policy_resolution_runs_off_the_event_loop():
    started = threading.Event()
    release = threading.Event()
    threads: list[str] = []
    profile = object()
    seen_profiles: list[object] = []

    def _resolver(strategy):
        threads.append(threading.current_thread().name)
        started.set()
        if not release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("policy gate was never released")
        return SimpleNamespace(risk_profile=profile, strategy=strategy)

    def _build_trade(result, verdict, resolved_profile):
        seen_profiles.append(resolved_profile)
        return _trade()

    kwargs = _pipeline_kwargs(resolve=_resolver, off_loop_marker=True)
    kwargs["build_trade"] = _build_trade

    task = asyncio.create_task(run_analysis_pipeline("BTC", **kwargs))
    await _run_while_blocked(started=started, release=release, task=task)

    run = await task

    assert run.status is AnalysisStatus.APPROVED
    assert len(threads) == 1
    assert threads[0] != threading.current_thread().name
    # The resolved risk profile is carried unchanged into sizing.
    assert seen_profiles == [profile]


@pytest.mark.asyncio
async def test_paper_policy_resolution_stays_on_the_event_loop():
    threads: list[str] = []

    def _resolver(strategy):
        threads.append(threading.current_thread().name)
        return SimpleNamespace(risk_profile=object(), strategy=strategy)

    run = await run_analysis_pipeline(
        "BTC", **_pipeline_kwargs(resolve=_resolver, off_loop_marker=False)
    )

    assert run.status is AnalysisStatus.APPROVED
    assert threads == [threading.current_thread().name]


@pytest.mark.asyncio
async def test_default_pipeline_keeps_synchronous_policy_resolution():
    """Callers that omit the flag keep the original synchronous call."""
    threads: list[str] = []

    def _resolver(strategy):
        threads.append(threading.current_thread().name)
        return SimpleNamespace(risk_profile=object(), strategy=strategy)

    run = await run_analysis_pipeline(
        "BTC", **_pipeline_kwargs(resolve=_resolver)
    )

    assert run.status is AnalysisStatus.APPROVED
    assert threads == [threading.current_thread().name]


@pytest.mark.asyncio
async def test_offloaded_unusable_equity_still_blocks_sizing():
    run = await run_analysis_pipeline(
        "BTC", **_pipeline_kwargs(resolve=lambda strategy: None, off_loop_marker=True)
    )

    assert run.status is AnalysisStatus.SIZING_UNAVAILABLE
    assert run.trade is None


@pytest.mark.asyncio
async def test_offloaded_policy_exceptions_still_propagate():
    def _boom(strategy):
        raise RuntimeError("wallet balance unavailable")

    with pytest.raises(RuntimeError, match="wallet balance unavailable"):
        await run_analysis_pipeline(
            "BTC",
            **_pipeline_kwargs(resolve=_boom, off_loop_marker=True),
        )


def _analyze_update():
    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC"]
    return update, context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "testnet,expected_off_loop", [(True, True), (False, False)]
)
async def test_analyze_offloads_policy_only_in_testnet(
    monkeypatch, testnet, expected_off_loop
):
    captured: dict = {}

    async def _fake_pipeline(coin, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            status=AnalysisStatus.SIZING_UNAVAILABLE,
            coin=coin,
            analysis={},
        )

    async def _aget_service():
        return SimpleNamespace(execution_mode="TESTNET" if testnet else "PAPER")

    monkeypatch.setattr(handlers, "_mode_is_testnet", lambda: testnet)
    monkeypatch.setattr(handlers, "_aget_trading_service", _aget_service)
    monkeypatch.setattr(handlers, "check_rate_limit", lambda *a, **k: True)
    monkeypatch.setattr(handlers, "run_analysis_pipeline", _fake_pipeline)

    update, context = _analyze_update()
    await handlers.analyze(update, context)

    assert captured["policy_off_loop"] is expected_off_loop
    # The same handler-level resolver is still injected.
    assert captured["resolve_trading_policy"] is handlers._resolve_trading_policy
    update.message.reply_text.assert_awaited_once()
