"""Focused tests for the TESTNET entry-gate offload (C6.2).

In TESTNET, ``evaluate_entry_gates`` reads the backend, which takes the
thread lock shared with the position monitor and may perform wallet HTTP
calls. That evaluation must run in a worker thread so the Telegram event
loop stays responsive. PAPER keeps its original synchronous call.

Every test injects fakes, so no network, credentials, orders or state file
is touched.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from strategy.parameters import DEFAULT_STRATEGY_PARAMETERS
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


def _service(mode, *, gate, backend, placed=None):
    """Build a fake trading service for one pipeline run."""

    def _place_trade(trade):
        placed.append(trade)
        return None

    return SimpleNamespace(
        execution_mode=mode,
        execution_backend=lambda: backend,
        place_trade=_place_trade,
        save_account=lambda path: None,
    )


def _pipeline_kwargs(*, service, gate):
    """Build one pipeline call that always reaches the entry gates."""
    return dict(
        strategy=DEFAULT_STRATEGY_PARAMETERS,
        paper_trading_enabled=True,
        analyze_coin=lambda coin, parameters=None: {"symbol": "BTC"},
        current_quote=lambda symbol: 100.0,
        make_decision=lambda result, parameters=None: object(),
        paper_mark_block=lambda: None,
        resolve_trading_policy=lambda strategy: SimpleNamespace(
            risk_profile=object(), strategy=strategy
        ),
        validate_trade=lambda decision, result, profile: object(),
        build_trade=lambda result, verdict, profile: _trade(),
        log_trade=lambda symbol, decision, verdict: True,
        paper_service_factory=lambda: service,
        paper_pause_state=lambda: SimpleNamespace(paused=False),
        before_analysis_paper_check=lambda *a, **k: None,
        apply_trailing_stop=lambda *a, **k: None,
        evaluate_entry_gates=gate,
        state_path=Path("unused-paper-state.json"),
        dispatch_alert=_noop_async,
        dispatch_entry_gate_alerts=_noop_async,
        portfolio_risk_limit=1.0,
        portfolio_exposure_limit=2.0,
        daily_loss_limit=3.0,
        max_open_positions=4,
        max_positions_per_symbol=5,
        max_exposure_per_symbol=6.0,
    )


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
            "entry-gate evaluation never started"
        )
        before = ticks
        await asyncio.sleep(0.05)

        # The loop kept scheduling other coroutines while the gate was
        # still blocked inside its worker thread.
        assert ticks > before + 10
        assert not task.done()
    finally:
        release.set()
        ticker.cancel()

    await asyncio.gather(task, ticker, return_exceptions=True)


@pytest.mark.asyncio
async def test_testnet_gate_runs_off_the_event_loop():
    started = threading.Event()
    release = threading.Event()
    threads: list[str] = []
    backend = object()
    seen_inputs: list[tuple] = []

    def _gate(gate_backend, trade, **limits):
        threads.append(threading.current_thread().name)
        seen_inputs.append((gate_backend, trade, limits))
        started.set()
        if not release.wait(10):  # pragma: no cover - failure path
            raise AssertionError("entry gate was never released")
        return SimpleNamespace(allowed=True)

    service = _service("TESTNET", gate=_gate, backend=backend, placed=[])
    kwargs = _pipeline_kwargs(service=service, gate=_gate)

    task = asyncio.create_task(run_analysis_pipeline("BTC", **kwargs))
    await _run_while_blocked(started=started, release=release, task=task)

    run = await task

    assert run.status is AnalysisStatus.PAPER_NOT_PLACED
    assert len(threads) == 1
    assert threads[0] != threading.current_thread().name
    # The gate received exactly the backend, trade and limits as before.
    gate_backend, trade, limits = seen_inputs[0]
    assert gate_backend is backend
    assert trade is run.trade
    assert limits == {
        "portfolio_risk_limit": 1.0,
        "portfolio_exposure_limit": 2.0,
        "daily_loss_limit": 3.0,
        "max_open_positions": 4,
        "max_positions_per_symbol": 5,
        "max_exposure_per_symbol": 6.0,
    }


@pytest.mark.asyncio
async def test_paper_gate_stays_on_the_event_loop():
    threads: list[str] = []

    def _gate(gate_backend, trade, **limits):
        threads.append(threading.current_thread().name)
        return SimpleNamespace(allowed=True)

    service = _service("PAPER", gate=_gate, backend=object(), placed=[])
    run = await run_analysis_pipeline(
        "BTC", **_pipeline_kwargs(service=service, gate=_gate)
    )

    assert run.status is AnalysisStatus.PAPER_NOT_PLACED
    assert threads == [threading.current_thread().name]


@pytest.mark.asyncio
async def test_offloaded_gate_rejection_is_preserved():
    outcome = SimpleNamespace(allowed=False, rejections=["risk"])
    trade = _trade()
    alerts: list[tuple] = []
    placed: list = []

    def _gate(gate_backend, gate_trade, **limits):
        return outcome

    async def _dispatch(trade_arg, outcome_arg):
        alerts.append((trade_arg, outcome_arg))

    service = _service("TESTNET", gate=_gate, backend=object(), placed=placed)
    kwargs = _pipeline_kwargs(service=service, gate=_gate)
    kwargs["build_trade"] = lambda result, verdict, profile: trade
    kwargs["dispatch_entry_gate_alerts"] = _dispatch

    run = await run_analysis_pipeline("BTC", **kwargs)

    assert run.status is AnalysisStatus.GATE_REJECTED
    assert run.gate_outcome is outcome
    assert run.trade is trade
    # The same alert is dispatched, once, with the same outcome.
    assert alerts == [(trade, outcome)]
    # A rejected gate never places an order.
    assert placed == []


@pytest.mark.asyncio
async def test_offloaded_gate_exception_still_fails_closed():
    placed: list = []

    def _gate(gate_backend, trade, **limits):
        raise RuntimeError("backend read failed")

    service = _service("TESTNET", gate=_gate, backend=object(), placed=placed)
    run = await run_analysis_pipeline(
        "BTC", **_pipeline_kwargs(service=service, gate=_gate)
    )

    assert run.status is AnalysisStatus.PAPER_FAILED
    assert isinstance(run.paper_error, RuntimeError)
    assert str(run.paper_error) == "backend read failed"
    assert placed == []
