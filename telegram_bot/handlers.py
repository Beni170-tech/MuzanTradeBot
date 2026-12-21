"""
MuzanTradeBot - Telegram Command Handlers
All user-facing command logic lives here.
"""

import asyncio
import logging
import math
import threading
from datetime import datetime
from typing import Any, Callable

logger = logging.getLogger(__name__)

from telegram import Update
from telegram.ext import ContextTypes

from config.settings import settings
from market.analyzer import analyze_coin, get_current_price
from brain.decision_engine import make_decision
from risk.risk_manager import validate_trade
from strategy.parameters import (
    DEFAULT_STRATEGY_PARAMETERS,
    StrategyParameters,
)
from strategy.trading_policy import TradingPolicy
from trader.paper.service import PaperTradingService
from trader.exchange.errors import (
    EmergencyStopChangedError,
    ExchangeError,
    ExchangeStateError,
)
from trader.exchange.service import TestnetTradingService
from trader.exchange.state import (
    DEFAULT_EXCHANGE_STATE_PATH,
    ExchangeStateStore,
)
from trader.exchange.protection import protection_label
from trader.paper.order import PaperOrder, PaperOrderStatus
from trader.paper.order import paper_exit_status, paper_exit_date
from trader.paper.rules import is_valid_exit_price
from trader.paper.sizing import (
    paper_mark_block,
    read_paper_equity,
    resolve_trading_policy,
)
from trader.paper.read_model import (
    CloseRequest,
    CloseRequestError,
    CloseTargetStatus,
    account_view,
    execute_close,
    history_view,
    open_positions_view,
    parse_close_request,
    positions_with_marks,
    recorded_mark,
    report_view,
    select_close_target,
    stats_view,
)
from trader.paper.analytics import (
    OverallPerformance,
    RiskMetrics,
    SymbolPerformance,
    ExposureMetrics,
    compute_overall_performance,
    compute_risk_metrics,
    compute_symbol_performance,
    exposure_metrics,
    get_recent_trades,
    group_by_symbol,
)
# The risk/concentration managers and analytics helpers below stay
# imported at handler scope on purpose: the gate decisions now live in
# trader.paper.entry_gates, and these names remain part of this
# module's patchable surface for integrations and tests.
from trader.paper.correlation_risk import (
    CorrelationRiskManager,
    trade_exposure,
)
from trader.paper.daily_risk import DailyRiskManager
from trader.paper.entry_gates import (
    RULE_DAILY_LOSS,
    RULE_MAX_OPEN_POSITIONS,
    RULE_PORTFOLIO_EXPOSURE,
    RULE_PORTFOLIO_RISK,
    RULE_SYMBOL_EXPOSURE,
    RULE_SYMBOL_POSITIONS,
    collect_entry_gate_metrics,
    evaluate_entry_gates,
)
from trader.paper.lifecycle import (
    PAPER_STATE_PATH as DEFAULT_PAPER_STATE_PATH,
    apply_trailing_stop,
    apply_trailing_stop_to_position,
    before_analysis_paper_check,
    bind_state_path,
    close_paper_position_for,
    initial_risk_distance,
    is_trail_active,
    mark_trail_active,
    paper_position_check,
    record_market_mark,
    valid_price,
)
from trader.paper.pause import (
    DEFAULT_PAUSE_STATE_PATH,
    PauseState,
    clear_pause,
    read_pause_state,
    request_pause,
)
from trader.paper.mark_freshness import MarksFreshnessResult
from trader.paper.max_open_positions import MaxOpenPositionsManager
from trader.paper.portfolio_risk import (
    PortfolioRiskManager,
    total_portfolio_risk,
    trade_risk,
)
from trader.trade import build_trade
from journal.journal import journal_status, log_trade
from alerts.manager import AlertManager, build_alert_manager
from telegram_bot.analyze_reporting import (
    dispatch_entry_gate_alerts,
    entry_gate_rejection_message,
    format_pnl_value as _format_pnl_value,
)
from trader.paper.analysis_service import (
    PAPER_STATUSES,
    AnalysisRun,
    AnalysisStatus,
    run_analysis_pipeline,
)
from telegram_bot.auth import authorization_status
from dashboard.report import format_report_message
from dashboard.status import format_status_message
from telegram_bot.settings_report import format_settings_message
from telegram_bot.rate_limit import (
    build_rate_limit_config,
    check_rate_limit,
    reset_rate_limit_state,
)

# Path for persisting paper account state. The value is shared with the
# paper lifecycle module through a call-time provider, so patching this
# attribute keeps redirecting handler and monitor writes alike.
PAPER_STATE_PATH = DEFAULT_PAPER_STATE_PATH
bind_state_path(lambda: PAPER_STATE_PATH)

# Pause control path. Read at call time, so patching this attribute
# redirects the pause gate and the /pause and /resume commands.
PAUSE_STATE_PATH = DEFAULT_PAUSE_STATE_PATH

# Module-level rate-limit configuration. This is built once at import time
# from settings, but the helper uses the live settings values so tests can
# monkeypatch settings before the handlers module is loaded or by patching
# telegram_bot.handlers.settings.
_rate_limit_config = build_rate_limit_config(
    commands_per_window=settings.TELEGRAM_COMMAND_RATE_LIMIT_PER_WINDOW,
    window_seconds=settings.TELEGRAM_COMMAND_RATE_WINDOW_SECONDS,
)

# Module-level paper service (lazy-loaded)
_paper_service: PaperTradingService | None = None

# Module-level testnet service (lazy-loaded). It is only ever built when
# EXECUTION_MODE=TESTNET, and it never shares state with the paper service.
_testnet_service: TestnetTradingService | None = None

# Serialises the one-time testnet build. It is a threading lock, not an
# asyncio one, because the build runs in a worker thread: concurrent first
# callers must wait for the same backend and the same startup
# reconciliation instead of creating a second backend.
_testnet_service_lock = threading.Lock()

# Exchange execution state (testnet only). Deliberately a different file
# from PAPER_STATE_PATH: a testnet position must never land in the paper
# account file, and a paper position must never land here.
EXCHANGE_STATE_PATH = DEFAULT_EXCHANGE_STATE_PATH


def _mode_is_testnet() -> bool:
    """Return True when execution is explicitly configured for TESTNET."""
    return bool(settings.is_testnet_mode())


def _execution_mode_label() -> str:
    """Return the execution-mode label used in replies and log lines."""
    return "TESTNET" if _mode_is_testnet() else "PAPER"


def _execution_badge() -> str:
    """Return the short badge that distinguishes PAPER from TESTNET."""
    return "🧪 TESTNET" if _mode_is_testnet() else "📄"


def _mode_noun() -> str:
    """Return the noun used in reply headings for the active mode.

    PAPER keeps its existing wording exactly; only TESTNET introduces the
    new labels, so nothing about the paper replies changes.
    """
    return "TESTNET" if _mode_is_testnet() else "Paper"


def _get_testnet_service() -> TestnetTradingService:
    """Return the testnet service, building it once on first use.

    The build is serialised by ``_testnet_service_lock``, so concurrent
    first callers share one backend and one startup reconciliation.

    Raises:
        ExchangeError: When the testnet backend cannot be configured, for
            example because credentials are missing. The caller reports
            that honestly; nothing falls back to paper trading.
    """
    global _testnet_service
    cached = _testnet_service
    if cached is not None:
        return cached

    with _testnet_service_lock:
        if _testnet_service is None:
            _testnet_service = _build_testnet_service()
        return _testnet_service


def _build_testnet_service() -> TestnetTradingService:
    """Configure the backend and run its startup reconciliation.

    Startup reconciliation is mandatory: it resolves any entry or close
    that was in flight when the process stopped, and it verifies each open
    position's protective orders. When it cannot run, new entries are
    blocked instead of trading against an unverified account.

    Callers must hold ``_testnet_service_lock``.
    """
    from trader.exchange.backend import create_testnet_backend
    from trader.exchange.errors import ExchangeError

    backend = create_testnet_backend(
        state_store=ExchangeStateStore(EXCHANGE_STATE_PATH)
    )
    try:
        report = backend.startup_reconcile()
    except ExchangeError as exc:
        logger.error(
            "Testnet startup reconciliation failed; new entries are "
            "blocked until the exchange can be verified: %s",
            exc,
        )
        backend.block_new_entries("startup_reconcile_failed")
    else:
        if report.adopted:
            logger.info(
                "Testnet startup reconciliation adopted %d position(s).",
                len(report.adopted),
            )
        if report.untracked_symbols:
            logger.warning(
                "Untracked testnet positions were found and NOT adopted: %s.",
                ", ".join(report.untracked_symbols),
            )
        if report.unprotected:
            logger.warning(
                "Testnet positions without confirmed protection: %s.",
                ", ".join(report.unprotected),
            )

    return TestnetTradingService(backend)


def _get_trading_service() -> PaperTradingService | TestnetTradingService:
    """Return the trading service for the configured execution mode.

    PAPER stays the default. TESTNET is only used when it was explicitly
    selected; there is no fallback in either direction.
    """
    if _mode_is_testnet():
        return _get_testnet_service()
    return _get_paper_service()


async def _aget_trading_service() -> PaperTradingService | TestnetTradingService:
    """Return the trading service without blocking the Telegram loop.

    TESTNET builds the backend and runs its startup reconciliation, both of
    which talk to the exchange over HTTP, so that work runs in a worker
    thread where ``_get_testnet_service`` can also wait on the build lock.
    Concurrent first callers therefore share exactly one backend and one
    startup reconciliation.

    PAPER is unchanged: the paper service is returned directly, exactly as
    ``_get_trading_service`` does, and nothing is moved off the loop.
    """
    if _mode_is_testnet():
        return await asyncio.to_thread(_get_trading_service)
    return _get_trading_service()


def _service_runs_off_loop(service: object) -> bool:
    """Return True when this service's reads must run in a worker thread.

    The TESTNET adapter performs wallet-balance HTTP calls and lock-taking
    backend reads, so its view operations are offloaded from the event
    loop. PAPER keeps its original synchronous calls.
    """
    return (
        str(getattr(service, "execution_mode", "")).strip().upper()
        == "TESTNET"
    )


async def _aget_service_read(
    read: Callable[..., Any],
    service: PaperTradingService | TestnetTradingService,
    **kwargs: Any,
) -> Any:
    """Run one service read-model builder, off the loop for TESTNET."""
    if _service_runs_off_loop(service):
        return await asyncio.to_thread(read, service, **kwargs)
    return read(service, **kwargs)


def _open_position_count(
    service: PaperTradingService | TestnetTradingService,
) -> int:
    """Return the number of open positions in one read."""
    return len(service.open_positions())


def _emergency_lock_snapshot(service: TestnetTradingService) -> tuple[str | None, int]:
    """Read the emergency lock reason and epoch atomically, off the loop."""
    return service.backend.emergency_lock_snapshot()


def _resume_problems(service: TestnetTradingService, report: Any) -> list[str]:
    """Return every reason the account is not clean after verification."""
    backend = service.backend
    problems: list[str] = []
    if backend.get_open_positions():
        problems.append("open positions remain (use /closeall)")
    if backend.unresolved_submissions():
        problems.append("unresolved order submissions remain")
    if backend.symbol_entry_blocks:
        problems.append("symbol entry blocks remain")
    if report.unprotected:
        problems.append("positions without confirmed protection remain")
    if report.quantity_mismatches:
        problems.append("quantity mismatches remain")
    if report.untracked_positions:
        problems.append(
            "untracked exchange positions remain: "
            + ", ".join(report.untracked_symbols)
        )
    return problems


def _status_service_snapshot(
    service: PaperTradingService | TestnetTradingService,
) -> tuple[Any, str | None, int, int]:
    """Read every service fact /status displays, in one pass.

    The reads are kept together so TESTNET performs one worker operation
    instead of several separate round trips to the exchange.

    Returns:
        ``(summary, entries_lock, open_count, closed_count)``.
    """
    summary = service.summary()
    entries_lock = (
        service.backend.entries_locked_reason
        if isinstance(service, TestnetTradingService)
        else None
    )
    return (
        summary,
        entries_lock,
        len(service.open_positions()),
        len(service.closed_positions()),
    )


async def _rate_limited(update: Update) -> bool:
    """Send the friendly rate-limit reply when this chat must wait.

    The check and its reply are shared by every rate-limited command so
    the message text stays in one place. ``check_rate_limit`` and the
    configuration are read from this module at call time, preserving the
    existing patch seams.

    Args:
        update: The incoming Telegram update.

    Returns:
        True when the request was rejected and the reply was sent, so the
        handler returns without doing any other work.
    """
    if check_rate_limit(update.effective_chat.id, _rate_limit_config):
        return False
    await update.message.reply_text(
        "⏳ Too many requests. Please wait a moment before trying again."
    )
    return True


# Module-level alert manager (lazy-loaded, Sprint 9A)
_alert_manager: AlertManager | None = None


def _get_alert_manager() -> AlertManager:
    """Get or create the alert manager (lazy initialization).

    The manager is built from settings and never raises: when alerts
    are disabled or unconfigured it is backed by a NullNotifier and
    every call is a no-op.
    """
    global _alert_manager
    if _alert_manager is None:
        _alert_manager = build_alert_manager(
            alerts_enabled=settings.ALERTS_ENABLED,
            chat_id=settings.TELEGRAM_ALERT_CHAT_ID,
            token=settings.TELEGRAM_BOT_TOKEN,
        )
    return _alert_manager


def _alerts_active() -> bool:
    """Return True when alerts are enabled in settings right now.

    This is the live dispatch gate: the caller (this handler layer)
    is responsible for checking ALERTS_ENABLED at call time, exactly
    like the other settings gates in the analyze flow. The
    AlertManager's constructor-time ``enabled`` snapshot is only a
    second layer of defense and cannot be consulted when the manager
    is replaced (e.g. by tests) — the live settings check here is
    what guarantees no alert method is awaited when alerts are
    disabled.
    """
    return bool(settings.ALERTS_ENABLED)


async def _dispatch_alert(event: str, *args) -> None:
    """Dispatch one alert event when alerts are enabled (never raises).

    Args:
        event: The AlertManager method name to invoke (e.g.
            "order_placed", "trade_rejected").
        *args: Arguments forwarded to the alert method.
    """
    if not _alerts_active():
        return
    manager = _get_alert_manager()
    method = getattr(manager, event, None)
    if method is None:
        logger.warning("Unknown alert event %r; alert dropped.", event)
        return
    try:
        await method(*args)
    except Exception:
        logger.warning(
            "Alert dispatch failed for %s; alert dropped.",
            event,
            exc_info=True,
        )


def _paper_pause_state() -> PauseState:
    """Read the global paper pause control from this module's path.

    Never raises: unreadable control state comes back as paused, so a
    broken control file blocks new entries instead of allowing them.
    """
    return read_pause_state(PAUSE_STATE_PATH)


# The bot module owns the background monitor. It registers a callable
# here at startup so handlers can report the monitor without importing
# the bot layer (and without a circular import).
_monitor_status_provider = None


def bind_monitor_status_provider(provider) -> None:
    """Register the callable that reports the paper monitor's state."""
    global _monitor_status_provider
    _monitor_status_provider = provider


def _monitor_status() -> str:
    """Report the monitor state, defaulting to disabled when unbound."""
    provider = _monitor_status_provider
    if provider is None:
        return "disabled"
    try:
        return provider()
    except Exception:
        logger.warning("Monitor status provider failed.", exc_info=True)
        return "unknown"


class PaperStateUnreadable(RuntimeError):
    """Raised when a saved paper account exists but cannot be trusted.

    A fresh account is never substituted for an unreadable one: doing so
    would invent a balance and let trades be sized from it. Callers must
    report the problem and leave trading untouched.
    """


def _get_paper_service() -> PaperTradingService:
    """Get or create the paper trading service (lazy initialization).

    Raises:
        PaperStateUnreadable: When the state file exists but cannot be
            read or validated. No account is created in that case.
    """
    global _paper_service
    if _paper_service is None:
        if PAPER_STATE_PATH.exists():
            try:
                _paper_service = PaperTradingService.load_account(
                    PAPER_STATE_PATH
                )
            except (OSError, ValueError) as exc:
                logger.error(
                    "Paper account state %s is unreadable; refusing to "
                    "trade from it: %s",
                    PAPER_STATE_PATH,
                    exc,
                )
                raise PaperStateUnreadable(
                    "the paper account state file is unreadable. No trading "
                    "action was taken. Restore or fix the state file, then "
                    "retry."
                ) from exc
        else:
            _paper_service = PaperTradingService.create_new_account(
                settings.ACCOUNT_BALANCE
            )
    return _paper_service


def _paper_equity_for_sizing() -> float:
    """Return the paper account equity used to size a new trade.

    Delegates to :func:`trader.paper.sizing.read_paper_equity`; the
    service is resolved here, at call time, so patching
    ``_get_paper_service`` on this module keeps working.
    """
    return read_paper_equity(_get_trading_service)


def _resolve_trading_policy(
    strategy: StrategyParameters,
) -> TradingPolicy | None:
    """Resolve the validated policy that drives this trade's sizing.

    Delegates to :func:`trader.paper.sizing.resolve_trading_policy`. The
    live settings and this module's patchable equity reader are injected
    at call time, so ``PAPER_TRADING`` and monkeypatched seams still
    decide whether and how the account is read.
    """
    if _mode_is_testnet():
        # Size a testnet trade from the exchange wallet equity, exactly as
        # paper mode sizes from the paper account, so the risk budget is
        # based on the capital actually at risk. An unreadable balance
        # blocks the trade instead of falling back to a configured value.
        equity = _paper_equity_for_sizing()
        if not math.isfinite(equity) or equity <= 0:
            return None
        return TradingPolicy.from_settings(
            settings, balance=equity, strategy=strategy
        )
    return resolve_trading_policy(
        strategy, settings, _paper_equity_for_sizing
    )


def _valid_current_price(value: object) -> float | None:
    """Return a usable execution price, or None."""
    return valid_price(value)


def _current_quote(symbol: str) -> float | None:
    """Fetch the fresh execution quote for a symbol, or None.

    Uses the existing simple-price helper (one request) and validates the
    result. Never falls back to a historical close or a stored price.
    """
    try:
        raw = get_current_price(symbol)
    except Exception:
        logger.warning(
            "Current market quote lookup failed for %s; trade blocked.",
            symbol,
            exc_info=True,
        )
        return None
    return _valid_current_price(raw)


def _quote_unavailable_message(analysis: dict) -> str:
    """Build the reply when the current execution quote is unavailable."""
    return (
        f"📊 Analysis for {analysis.get('symbol', '?')}\n\n"
        f"Trend: {analysis.get('trend', 'Unknown')}\n"
        f"Signal: {analysis.get('signal', 'Unknown')}\n"
        f"Confidence: {analysis.get('confidence', 'Unknown')}%\n\n"
        f"⛔ Trade Blocked: current market quote unavailable\n"
        "   A valid current price could not be obtained for this symbol.\n"
        "   The last historical close is never used as an execution price.\n"
        "   No trade was placed.\n"
        "   Try again once market data is available."
    )


def _paper_mark_block() -> MarksFreshnessResult | None:
    """Return the freshness result that forbids sizing, or None.

    Delegates to :func:`trader.paper.sizing.paper_mark_block` with the
    live settings and the patchable service factory, so the gate order,
    fail-closed behaviour and seam surface are unchanged.
    """
    if _mode_is_testnet():
        # Testnet equity comes from the exchange wallet, not from recorded
        # paper marks, so the paper mark-freshness gate does not apply.
        return None
    return paper_mark_block(
        paper_trading=settings.PAPER_TRADING,
        monitor_interval_seconds=settings.PAPER_MONITOR_INTERVAL_SECONDS,
        service_factory=_get_paper_service,
    )


def _stale_mark_message(analysis: dict, block: MarksFreshnessResult) -> str:
    """Build the Telegram reply that explains a stale-mark block."""
    return (
        f"📊 Analysis for {analysis.get('symbol', '?')}\n\n"
        f"Price: {analysis.get('price')}\n"
        f"Trend: {analysis.get('trend', 'Unknown')}\n"
        f"Signal: {analysis.get('signal', 'Unknown')}\n"
        f"Confidence: {analysis.get('confidence', 'Unknown')}%\n\n"
        f"⛔ Trade Blocked: market-price data is stale or unavailable\n"
        f"   {block.reason}\n"
        f"   Sizing needs a verified market mark for every open position "
        f"no older than {block.max_age_seconds:.0f}s.\n"
        f"   The trade was not placed and no fallback balance was used.\n"
        f"   Wait for the position monitor to refresh prices, then try again."
    )


def _sizing_unavailable_message(symbol: str) -> str:
    """Build the reply when paper equity cannot drive position sizing."""
    return (
        f"📊 Analysis for {symbol}\n\n"
        f"⛔ Trade Blocked: paper account equity unavailable\n"
        "   Position sizing requires a positive account equity.\n"
        "   The paper account state could not be read or reported no "
        "usable capital.\n"
        "   No trade was placed and no fallback balance was used."
    )


def _format_pnl_label(order: PaperOrder) -> str:
    """Return WIN / LOSS / BREAKEVEN label for a closed order."""
    if order.realized_pnl > 0:
        return "WIN"
    if order.realized_pnl < 0:
        return "LOSS"
    return "BREAKEVEN"


# ---------------------------------------------------------------------------
# Paper position lifecycle
# ---------------------------------------------------------------------------
# The lifecycle rules (market marks, SL/TP checks, trailing stops) live in
# trader.paper.lifecycle so the background monitor and the command handlers
# share one implementation. The helpers below are the handler layer's
# patchable entry points: they forward the module's PAPER_STATE_PATH, so
# monkeypatching it still redirects every state write.


def _apply_trailing_stop(
    service: PaperTradingService, symbol: str, current_price: float
) -> tuple[bool, float | None, float | None] | None:
    """Apply trailing stop logic to the first open position for a symbol.

    Trailing stops are a paper-trading feature. A testnet position is
    protected by fixed exchange-side stop and target orders, and moving
    those would require cancelling and re-placing them (a change that can
    leave the position briefly unprotected), so TESTNET does not trail.
    """
    if _mode_is_testnet():
        return None
    return apply_trailing_stop(
        service, symbol, current_price, state_path=PAPER_STATE_PATH
    )


def _initial_risk_distance(position: object) -> float | None:
    """Return the fixed entry-to-stop risk distance for a position."""
    return initial_risk_distance(position)


def _apply_trailing_stop_to_position(
    service: PaperTradingService,
    position: PaperOrder,
    current_price: float,
) -> tuple[bool, float | None, float | None] | None:
    """Apply trailing stop logic to one exact open paper position."""
    return apply_trailing_stop_to_position(
        service, position, current_price, state_path=PAPER_STATE_PATH
    )


def _is_trail_active(position: object) -> bool:
    """Return True when the position's trailing stop is already active."""
    return is_trail_active(position)


def _mark_trail_active(position: object) -> None:
    """Mark the position as having an active trailing stop."""
    mark_trail_active(position)


def _record_market_mark(position: object, current_price: object) -> bool:
    """Record a validated current market price on a paper position."""
    return record_market_mark(position, current_price)


def _before_analysis_paper_check(
    service: PaperTradingService, symbol: str, current_price: float
) -> PaperOrder | None:
    """Run the pre-entry position check for the active execution mode.

    In PAPER the bot owns the stop and target and closes on a breach. In
    TESTNET the exchange owns them, so the bot reconciles its records
    instead of sending a second closing order.
    """
    if isinstance(service, TestnetTradingService):
        service.reconcile_for_analysis(symbol, current_price)
        return None
    return before_analysis_paper_check(
        service, symbol, current_price, state_path=PAPER_STATE_PATH
    )


def _paper_position_check(
    service: PaperTradingService,
    position: PaperOrder,
    current_price: float,
    *,
    by_id: bool = True,
    symbol: str | None = None,
) -> PaperOrder | None:
    """Check one exact open paper position for a stop-loss / take-profit."""
    return paper_position_check(
        service,
        position,
        current_price,
        by_id=by_id,
        symbol=symbol,
        state_path=PAPER_STATE_PATH,
    )


def _close_paper_position_for(
    service: PaperTradingService,
    position: PaperOrder,
    exit_price: float,
    status: PaperOrderStatus,
    *,
    by_id: bool,
    symbol: str | None = None,
) -> PaperOrder | None:
    """Close either the exact order id or the first position by symbol."""
    return close_paper_position_for(
        service,
        position,
        exit_price,
        status,
        by_id=by_id,
        symbol=symbol,
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    if await _rate_limited(update):
        return

    paper_status = "Enabled" if settings.PAPER_TRADING else "Disabled"
    guardian_status = "Active" if settings.GUARDIAN_MODE else "Inactive"

    message = (
        f"🛡️ Guardian Mode {guardian_status}\n\n"
        "Welcome to MuzanTradeBot.\n\n"
        "Status:\n"
        "✅ Healthy\n"
        f"📄 Paper Trading: {paper_status}"
    )
    await update.message.reply_text(message)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    if await _rate_limited(update):
        return

    message = (
        "📋 Available Commands:\n\n"
        "/start - Initialize bot and check status\n"
        "/help - Show this help message\n"
        "/ping - Check if bot is alive\n"
        "/version - Show bot version\n"
        "/analyze <COIN> - Analyze a coin (e.g. /analyze BTC)\n"
        "/paper - Show paper account summary\n"
        "/positions - Show open paper positions\n"
        "/history - Show closed paper trades\n"
        "/close <SYMBOL> <EXIT_PRICE> [ORDER_ID] - Close a paper position\n"
        "  (ORDER_ID is required when several positions share a symbol)\n"
        "/stats - Show paper trading performance dashboard\n"
        "/report - Show the paper performance report (all time, today, "
        "7 days, by symbol)\n"
        "/pause [reason] - Block new paper entries (positions stay open)\n"
        "/emergency_stop - TESTNET only: block all new entries immediately\n"
        "/resume - Allow new paper entries again (TESTNET: unlock after a "
        "clean check)\n"
        "/status - Show operational status (pause, monitor, journal)\n"
        "/settings - Show execution mode, limits, access and alerts"
    )
    await update.message.reply_text(message)


async def ping(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /ping command."""
    if await _rate_limited(update):
        return

    await update.message.reply_text("🏓 Pong!")


async def version(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /version command."""
    if await _rate_limited(update):
        return

    from main import __version__
    await update.message.reply_text(f"MuzanTradeBot v{__version__}")


def _entry_gate_rejection_message(trade, outcome) -> str:
    """Render the /analyze rejection text for one entry gate outcome.

    The handler-level dependency lookup is preserved: the display
    helpers are resolved here, at call time, from this module's
    globals, so monkeypatching ``trade_risk_value``,
    ``trade_exposure`` or ``_format_pnl_value`` on
    ``telegram_bot.handlers`` still changes the rendered text exactly
    as it did before the extraction. The wording lives in
    :mod:`telegram_bot.analyze_reporting`.
    """
    return entry_gate_rejection_message(
        trade,
        outcome,
        pnl_formatter=_format_pnl_value,
        risk_value=trade_risk_value,
        exposure=trade_exposure,
    )


async def _dispatch_entry_gate_alerts(trade, outcome) -> None:
    """Dispatch the rejection alerts through this module's dispatcher.

    The two-argument handler entry point is preserved, and the handler's
    live ``_dispatch_alert`` is injected into the shared implementation.
    That keeps the ``ALERTS_ENABLED`` check, the patchable alert manager
    and the fail-safe dispatch semantics in the handler layer, while the
    alert types, payloads and ordering live in
    :mod:`telegram_bot.analyze_reporting`.
    """
    await dispatch_entry_gate_alerts(
        trade, outcome, dispatch_alert=_dispatch_alert
    )


def _is_testnet_run() -> bool:
    """Return True when this reply describes TESTNET execution."""
    return _mode_is_testnet()


def _testnet_rejection_reason(service: TestnetTradingService) -> str:
    """Return the backend's last refusal reason, or an empty string.

    The reason is a short internal code (for example ``duplicate_order``),
    never a credential, URL or exchange payload. The caller runs this read
    through ``_aget_service_read`` so TESTNET never blocks the event loop.
    """
    try:
        backend = service.backend
    except Exception:
        return ""
    reason = getattr(backend, "last_rejection", None)
    return str(reason) if reason else ""


def _format_analysis_message(
    run: AnalysisRun, testnet_rejection_reason: str = ""
) -> str:
    """Render the Telegram reply for one /analyze orchestration result.

    All message text lives here: the orchestration service returns a
    structured result and never formats user-facing output.
    """
    if run.status is AnalysisStatus.QUOTE_UNAVAILABLE:
        return _quote_unavailable_message(run.analysis)
    if run.status is AnalysisStatus.STALE_MARKS:
        return _stale_mark_message(run.analysis, run.stale_block)
    if run.status is AnalysisStatus.SIZING_UNAVAILABLE:
        return _sizing_unavailable_message(run.coin)

    trade = run.trade
    message = (
        f"📊 Analysis for {trade.symbol}\n\n"
        f"Price: {trade.price}\n"
        f"Trend: {trade.trend}\n"
        f"Signal: {trade.signal}\n"
        f"Confidence: {trade.confidence}%\n\n"
        f"🧠 Decision: {trade.decision}\n"
    )

    if not trade.approved:
        message += f"🛑 Risk: {trade.risk_verdict}\n"
        if trade.risk_reasons:
            message += "\n".join(
                f"• {reason}" for reason in trade.risk_reasons
            )
        return message

    message += (
        f"✅ Risk: {trade.risk_verdict}\n"
        f"💰 Position Size: {trade.position_size}\n"
        f"🛑 Stop Loss: {trade.stop_loss}\n"
        f"🎯 Take Profit: {trade.take_profit}\n"
    )

    if run.status not in PAPER_STATUSES:
        return message

    if run.sltp_closed is not None:
        sltp_closed = run.sltp_closed
        message += (
            f"\n📄 Paper Order: CLOSED (SL/TP)\n"
            f"   Symbol: {sltp_closed.symbol}\n"
            f"   Side: {sltp_closed.side.value}\n"
            f"   Exit Price: ${sltp_closed.exit_price:.2f}\n"
            f"   Exit Status: {paper_exit_status(sltp_closed)}\n"
            f"   Realized PnL: ${sltp_closed.realized_pnl:.2f} "
            f"({_format_pnl_label(sltp_closed)})"
        )

    if run.trail_result is not None:
        _, old_stop, new_stop = run.trail_result
        message += (
            f"\n📄 Paper Order: TRAILING STOP UPDATED\n"
            f"   Symbol: {trade.symbol}\n"
            f"   Stop Loss: ${old_stop:.2f} → ${new_stop:.2f}"
        )

    if run.status is AnalysisStatus.GATE_REJECTED:
        message += _entry_gate_rejection_message(trade, run.gate_outcome)
    elif run.status is AnalysisStatus.PAUSED:
        message += (
            "\n\n⏸ Paper Trading Paused\n"
            "   No new paper entry was placed.\n"
            "   Existing positions remain monitored.\n"
            "   Use /resume to re-enable new entries."
        )
    elif run.status is AnalysisStatus.PAPER_PLACED:
        paper_order = run.paper_order
        if _is_testnet_run():
            heading = "\n🧪 TESTNET Order: PLACED"
        else:
            heading = "\n📄 Paper Order: PLACED"
        message += (
            f"{heading}\n"
            f"   Order ID: {paper_order.order_id}\n"
            f"   Status: {paper_order.status.value}\n"
            f"   Quantity: {paper_order.quantity}\n"
            f"   Entry: ${paper_order.entry_price:.2f}\n"
            f"   Stop Loss: ${paper_order.stop_loss:.2f}\n"
            f"   Take Profit: ${paper_order.take_profit:.2f}\n"
            f"   Side: {paper_order.side.value}"
        )
        if _is_testnet_run():
            label = protection_label(paper_order)
            if label == "PROTECTED":
                message += (
                    "\n   Protection: PROTECTED (exchange stop + target "
                    "confirmed)"
                )
            else:
                message += (
                    f"\n   Protection: {label}\n"
                    "   ⚠️ Exchange-side stop/target are NOT confirmed.\n"
                    "   This position is UNPROTECTED; new entries are "
                    "blocked.\n"
                    "   Check /positions and the bot logs immediately."
                )
    elif run.status is AnalysisStatus.PAPER_NOT_PLACED:
        if _is_testnet_run():
            reason = testnet_rejection_reason
            message += (
                "\n\n⚠️ TESTNET Order: NOT PLACED\n"
                "   The exchange backend did not open a position for this\n"
                "   request. No order is reported as filled.\n"
                + (f"   Reason: {reason}\n" if reason else "")
                + "   Check /positions before retrying."
            )
        else:
            message += (
                "\n\n⚠️ Paper Order: NOT PLACED\n"
                "   No new paper position was opened by this request.\n"
                "   The paper broker rejected the order (most often because an\n"
                "   identical position is already open).\n"
                "   Check /positions before retrying."
            )
    elif run.status is AnalysisStatus.PAPER_FAILED:
        if _is_testnet_run():
            message += (
                "\n\n❌ TESTNET Execution Failed\n"
                "   The exchange step did not complete.\n"
                "   No confirmed fill is reported as placed.\n"
                "   An order may still exist on the exchange; /positions "
                "reconciles\n"
                "   before reporting. Check the bot logs before retrying."
            )
        else:
            message += (
                "\n\n❌ Paper Execution Failed\n"
                "   The paper trading step did not complete.\n"
                "   No confirmed order is reported as placed.\n"
                "   Check /positions before retrying; "
                "see the bot logs for details."
            )

    return message


async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Analyze a cryptocurrency through the full Guardian Mode pipeline."""
    if await _rate_limited(update):
        return

    if context.args:
        coin = context.args[0].upper()
    else:
        await update.message.reply_text(
            "❌ Please provide a coin.\n\nExample:\n/analyze BTC"
        )
        return

    # In TESTNET, build the backend (and run its startup reconciliation)
    # before the pipeline asks for the service, so the pipeline's own
    # synchronous factory calls hit a cached service instead of doing HTTP
    # on the event loop. If that initialization fails, stop here: letting
    # the pipeline continue would make its synchronous factory calls retry
    # the same network initialization on the event loop, and paper trading
    # must never stand in for the account the operator selected.
    service: PaperTradingService | TestnetTradingService | None = None
    if _mode_is_testnet():
        try:
            service = await _aget_trading_service()
        except Exception as exc:
            logger.error(
                "Testnet service initialization failed; /analyze stopped "
                "before analysis: %s",
                exc,
                exc_info=True,
            )
            await update.message.reply_text(
                "❌ TESTNET Initialization Failed\n"
                "   The exchange backend could not be configured or its\n"
                "   startup reconciliation did not complete.\n"
                "   No analysis was run and no order was placed.\n"
                "   Check the bot logs, then retry."
            )
            return

    # One strategy instance drives analysis and the decision; the risk
    # profile is resolved only after the quote and freshness gates, so
    # paper equity is fresh at the moment sizing happens. Every
    # dependency is resolved here, at call time, so this module's
    # patchable surface stays authoritative.
    run = await run_analysis_pipeline(
        coin,
        strategy=DEFAULT_STRATEGY_PARAMETERS,
        paper_trading_enabled=settings.PAPER_TRADING or _mode_is_testnet(),
        analyze_coin=analyze_coin,
        current_quote=_current_quote,
        make_decision=make_decision,
        paper_mark_block=_paper_mark_block,
        resolve_trading_policy=_resolve_trading_policy,
        policy_off_loop=_mode_is_testnet(),
        validate_trade=validate_trade,
        build_trade=build_trade,
        log_trade=log_trade,
        paper_pause_state=_paper_pause_state,
        paper_service_factory=_get_trading_service,
        before_analysis_paper_check=_before_analysis_paper_check,
        apply_trailing_stop=_apply_trailing_stop,
        evaluate_entry_gates=evaluate_entry_gates,
        state_path=PAPER_STATE_PATH,
        dispatch_alert=_dispatch_alert,
        dispatch_entry_gate_alerts=_dispatch_entry_gate_alerts,
        portfolio_risk_limit=settings.PORTFOLIO_RISK_LIMIT,
        portfolio_exposure_limit=settings.PORTFOLIO_EXPOSURE_LIMIT,
        daily_loss_limit=settings.PORTFOLIO_DAILY_LOSS_LIMIT,
        max_open_positions=settings.PORTFOLIO_MAX_OPEN_POSITIONS,
        max_positions_per_symbol=(
            settings.PORTFOLIO_MAX_POSITIONS_PER_SYMBOL
        ),
        max_exposure_per_symbol=settings.PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL,
    )

    testnet_rejection_reason = ""
    if service is not None and run.status is AnalysisStatus.PAPER_NOT_PLACED:
        testnet_rejection_reason = await _aget_service_read(
            _testnet_rejection_reason, service
        )

    await update.message.reply_text(
        _format_analysis_message(run, testnet_rejection_reason)
    )


# ---------------------------------------------------------------------------
# Paper Trading Management Commands (Sprint 6B)
# ---------------------------------------------------------------------------

async def settings_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show operational settings without exposing credentials."""
    if await _rate_limited(update):
        return

    message = format_settings_message(
        execution_mode=settings.EXECUTION_MODE,
        paper_trading=settings.PAPER_TRADING,
        guardian_mode=settings.GUARDIAN_MODE,
        portfolio_risk_limit=settings.PORTFOLIO_RISK_LIMIT,
        portfolio_exposure_limit=settings.PORTFOLIO_EXPOSURE_LIMIT,
        daily_loss_limit=settings.PORTFOLIO_DAILY_LOSS_LIMIT,
        max_open_positions=settings.PORTFOLIO_MAX_OPEN_POSITIONS,
        max_positions_per_symbol=(
            settings.PORTFOLIO_MAX_POSITIONS_PER_SYMBOL
        ),
        max_exposure_per_symbol=(
            settings.PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL
        ),
        authorization_status=authorization_status(),
        alerts_enabled=settings.ALERTS_ENABLED,
        alert_chat_configured=bool(settings.TELEGRAM_ALERT_CHAT_ID),
    )
    await update.message.reply_text(message)


async def paper_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show paper account summary."""
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    view = await _aget_service_read(account_view, service)
    summary = view.summary
    open_positions = view.open_positions
    closed_positions = view.recent_closed

    message = (
        f"{_execution_badge()} {_mode_noun()} Account Summary\n\n"
        f"Balance: ${summary.current_balance:.2f}\n"
        f"{_equity_display(summary, open_positions)}\n"
        f"Open Positions: {len(open_positions)}\n"
        f"Closed Positions: {summary.closed_count}\n"
        f"Realized PnL: ${summary.total_realized_pnl:.2f}\n"
        f"{_unrealized_pnl_display(summary, open_positions)}"
    )

    if open_positions:
        message += "\n\n📌 Open Positions:\n"
        for pos in open_positions:
            message += (
                f"\n  {pos.symbol} {pos.side.value}\n"
                f"  Entry: ${pos.entry_price:.2f}\n"
                f"  Qty: {pos.quantity}\n"
                f"  {_position_mark_display(pos)}"
            )

    if closed_positions:
        message += "\n\n📜 Recently Closed:\n"
        for pos in closed_positions[:5]:
            message += (
                f"\n  {pos.symbol} - {pos.side.value}\n"
                f"  Exit: ${pos.exit_price:.2f} | "
                f"PnL: ${pos.realized_pnl:.2f} ({_format_pnl_label(pos)})"
            )

    await update.message.reply_text(message)


async def positions_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show all open paper positions."""
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    open_positions = await _aget_service_read(open_positions_view, service)

    if not open_positions:
        await update.message.reply_text(
            f"📭 No open {_mode_noun().lower()} positions."
        )
        return

    message = f"📌 Open {_mode_noun()} Positions:\n\n"
    for pos in open_positions:
        message += (
            f"{pos.symbol} {pos.side.value}\n"
            f"  Entry: ${pos.entry_price:.2f}\n"
            f"  Qty: {pos.quantity}\n"
            f"  {_position_mark_display(pos)}\n\n"
        )

    await update.message.reply_text(message)


async def history_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show recently closed paper trades."""
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    view = await _aget_service_read(history_view, service)
    closed_positions = view.recent_closed

    if not closed_positions:
        await update.message.reply_text(
            f"📭 No closed {_mode_noun().lower()} trades yet."
        )
        return

    message = f"📜 Closed {_mode_noun()} Trades (most recent first):\n\n"
    for pos in closed_positions:
        label = _format_pnl_label(pos)
        message += (
            f"{pos.symbol} {pos.side.value}\n"
            f"  Entry: ${pos.entry_price:.2f}\n"
            f"  Exit: ${pos.exit_price:.2f}\n"
            f"  Qty: {pos.quantity}\n"
            f"  Realized PnL: ${pos.realized_pnl:.2f} ({label})\n"
            f"  Closed: {paper_exit_status(pos)}\n"
            f"  Date: {paper_exit_date(pos)}\n\n"
        )

    await update.message.reply_text(message)


def _position_choice_line(position: PaperOrder) -> str:
    """Format one open position for a disambiguation list."""
    side = (
        position.side.value
        if hasattr(position.side, "value")
        else str(position.side)
    )
    return (
        f"  • {position.order_id} — {side} qty {position.quantity} "
        f"entry ${position.entry_price:.2f} "
        f"(SL ${position.stop_loss:.2f} / TP ${position.take_profit:.2f})"
    )


async def close_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Close one open paper position.

    Usage: /close <SYMBOL> <EXIT_PRICE> [ORDER_ID]

    A single open position for the symbol can be closed without an id,
    preserving the original behaviour. When several positions share the
    symbol, nothing is closed until the exact order id is supplied, so a
    manual close can never hit the wrong position or close them all.
    """
    if await _rate_limited(update):
        return

    # Everything up to the service lookup stays pure argument work, so a
    # rejected price never loads the account, touches positions, balances,
    # storage or alerts. The lower-level close path enforces the same rule,
    # so a direct caller cannot bypass it either.
    parsed = parse_close_request(
        context.args, is_valid_price=is_valid_exit_price
    )
    if parsed.error is CloseRequestError.USAGE:
        await update.message.reply_text(
            "❌ Usage: /close <SYMBOL> <EXIT_PRICE> [ORDER_ID]\n\n"
            "Examples:\n"
            "/close BTC 110.00\n"
            "/close BTC 110.00 <ORDER_ID>  (required when several "
            "positions share a symbol)"
        )
        return
    if parsed.error is CloseRequestError.NOT_A_NUMBER:
        await update.message.reply_text(
            f"❌ Invalid exit price: '{parsed.raw_price}'. "
            "Please provide a valid number."
        )
        return
    if parsed.error is CloseRequestError.INVALID_PRICE:
        await update.message.reply_text(
            f"❌ Invalid exit price: '{parsed.raw_price}'. "
            "Exit price must be a finite number greater than 0."
        )
        return

    request = parsed.request
    symbol = request.symbol
    exit_price = request.exit_price

    service = await _aget_trading_service()
    if isinstance(service, TestnetTradingService):
        # Positions carry exchange symbols (BTCUSDT) in TESTNET mode, so
        # the operator-supplied bot symbol is mapped before selection.
        try:
            exchange_symbol = service.backend.to_exchange_symbol(symbol)
        except ValueError:
            exchange_symbol = symbol
        request = CloseRequest(
            symbol=exchange_symbol,
            exit_price=exit_price,
            order_id=request.order_id,
        )
        symbol = exchange_symbol
    selection = await _aget_service_read(
        select_close_target, service, request=request
    )

    if selection.status is CloseTargetStatus.NO_POSITION:
        await update.message.reply_text(
            f"❌ No open {_mode_noun().lower()} position found for {symbol}."
        )
        return

    if selection.status is CloseTargetStatus.AMBIGUOUS:
        choices = "\n".join(
            _position_choice_line(position)
            for position in selection.symbol_positions
        )
        await update.message.reply_text(
            f"⚠️ Multiple open positions for {symbol} — "
            "nothing was closed.\n\n"
            f"{choices}\n\n"
            "Re-run with the exact position ID:\n"
            f"/close {symbol} {exit_price:g} <ORDER_ID>"
        )
        return

    if selection.status is CloseTargetStatus.ID_NOT_FOUND:
        choices = "\n".join(
            _position_choice_line(position)
            for position in selection.symbol_positions
        )
        await update.message.reply_text(
            f"❌ No open {symbol} position with ID "
            f"'{request.order_id}' — nothing was closed.\n\n"
            f"Available {symbol} position IDs:\n{choices}\n\n"
            "Re-run with the exact position ID:\n"
            f"/close {symbol} {exit_price:g} <ORDER_ID>"
        )
        return

    target = selection.target
    if isinstance(service, TestnetTradingService):
        # A testnet close is serialised against reconciliation by the backend
        # thread lock and performs HTTP; run it in a worker thread so polling
        # never waits on it.
        result = await asyncio.to_thread(
            execute_close,
            service,
            target,
            exit_price,
            PAPER_STATE_PATH,
        )
    else:
        result = execute_close(
            service,
            target,
            exit_price,
            PAPER_STATE_PATH,
        )

    if result is None:
        # Rejected without mutation: either the position was no longer
        # open by the time the close ran, or the pre-flight state write
        # failed. Neither path changes the balance or any position.
        await update.message.reply_text(
            "❌ Close Rejected — nothing was closed or changed.\n\n"
            f"Symbol: {symbol}\n"
            f"Order ID: {target.order_id}\n\n"
            "The position is no longer open, or the paper state file "
            "could not be written.\n"
            "No balance change was applied. Check /status and the bot "
            "logs before retrying."
        )
        return

    order = result.order
    new_balance = result.new_balance

    if result.persisted:
        if _is_testnet_run():
            heading = "✅ TESTNET Position Closed and Saved"
        else:
            heading = "✅ Position Closed and Saved"
        status_note = ""
    else:
        # The close did happen in memory, but disk still holds the old
        # account. Never present this as a completed saved close.
        heading = "⚠️ Close Applied in Memory — NOT Persisted"
        status_note = (
            "\n\n⚠️ The close could not be saved to disk.\n"
            "   The account in memory is updated, but a restart restores "
            "the\n"
            "   last saved state, which may still contain this position.\n"
            "   Check /status and the bot logs. Retrying now is rejected "
            "because\n"
            "   the position is already closed in memory."
        )

    message = (
        f"{heading}\n\n"
        f"Symbol: {order.symbol}\n"
        f"Order ID: {order.order_id}\n"
        f"Side: {order.side.value}\n"
        f"Exit Price: ${order.exit_price:.2f}\n"
        f"Realized PnL: ${order.realized_pnl:.2f} ({_format_pnl_label(order)})\n"
        f"Updated Balance: ${new_balance:.2f}"
    ) + status_note
    await update.message.reply_text(message)


async def emergency_stop_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Block all new TESTNET entries until an operator explicitly resumes.

    The lock is persisted in the exchange state and gates the backend
    itself, so it holds even when /analyze is called directly or the bot
    restarts. Existing positions keep their exchange-side protection; this
    command sends no order of any kind.
    """
    if await _rate_limited(update):
        return

    if not _mode_is_testnet():
        await update.message.reply_text(
            "🛑 /emergency_stop is TESTNET only.\n\n"
            "PAPER mode is unchanged; use /pause to block new paper "
            "entries."
        )
        return

    service = await _aget_trading_service()
    try:
        # The lock is written to disk under the backend's thread lock, which
        # reconciliation may hold while it talks to the exchange: never wait
        # for it on the event loop.
        await asyncio.to_thread(service.emergency_stop, "operator_emergency_stop")
    except ExchangeStateError:
        await update.message.reply_text(
            "❌ Emergency stop could NOT be saved to disk.\n\n"
            "It is active for this process only and would be lost on "
            "restart.\n"
            "Check the bot logs and retry. No order was sent."
        )
        return
    except ExchangeError:
        await update.message.reply_text(
            "❌ Emergency stop could not be applied.\n"
            "No order was sent. Check the bot logs and retry."
        )
        return

    open_count = await _aget_service_read(_open_position_count, service)
    await update.message.reply_text(
        "🛑 EMERGENCY STOP ENGAGED\n\n"
        "New TESTNET entries are blocked immediately and after a restart.\n"
        f"Open positions: {open_count} (their exchange-side stop and "
        "target keep working).\n\n"
        "No order was sent and no position was changed.\n"
        "/resume unlocks entries only after the exchange verifies the "
        "account is clean."
    )


# ---------------------------------------------------------------------------
# Paper Trading Performance Analytics (Sprint 6D)
# ---------------------------------------------------------------------------


def _format_streak(streak: int) -> str:
    """Format a win/loss streak for display."""
    if streak > 0:
        return f"+{streak} wins"
    if streak < 0:
        return f"{streak} losses"
    return "None"


def _format_infnan(value: float | None) -> str:
    """Format a float that may be inf or None for display."""
    if value is None:
        return "N/A"
    if value == float("inf"):
        return "∞"
    if value == float("-inf"):
        return "-∞"
    return f"{value:.2f}"


def _recorded_mark(pos) -> float | None:
    """Return the position's usable recorded market mark, or None.

    Only a finite, strictly positive number counts as a mark. Anything
    else (missing, None, or an unexpected value) is treated as "no mark
    recorded yet" so displays can never invent a valuation.
    """
    return recorded_mark(pos)


def _positions_with_marks(open_positions) -> list:
    """Return the open positions that carry a recorded market mark."""
    return positions_with_marks(open_positions)


def _equity_display(summary, open_positions) -> str:
    """Return the equity line, labelled by how fresh its valuation is.

    Equity only includes unrealized PnL for positions with a recorded
    market mark. Command handlers do not fetch prices, so marked equity
    is presented as based on last recorded marks rather than live
    prices, and unmarked positions are called out explicitly.
    """
    if not open_positions:
        return f"Equity: ${summary.equity:.2f}"

    marked = _positions_with_marks(open_positions)
    if not marked:
        return (
            f"Equity: ${summary.equity:.2f} "
            "(settled balance; no market marks recorded yet)"
        )

    line = (
        f"Equity: ${summary.equity:.2f} "
        "(based on last recorded marks, not live prices)"
    )
    missing = len(open_positions) - len(marked)
    if missing:
        line += f" — {missing} position(s) without a mark excluded"
    return line


def _unrealized_pnl_display(
    summary, open_positions, label: str = "Unrealized PnL"
) -> str:
    """Return the unrealized PnL line without faking missing marks."""
    if not open_positions:
        return f"{label}: ${summary.open_pnl:.2f}"

    marked = _positions_with_marks(open_positions)
    if not marked:
        return f"{label}: unavailable (no market mark recorded yet)"

    line = f"{label}: ${summary.open_pnl:.2f} (last recorded marks)"
    missing = len(open_positions) - len(marked)
    if missing:
        line += f" — {missing} position(s) without a mark excluded"
    return line


def _position_mark_display(pos) -> str:
    """Return the per-position mark/PnL lines for open position displays."""
    mark = _recorded_mark(pos)
    if mark is None:
        return "Unrealized PnL: unavailable (no market mark recorded yet)"
    return (
        f"Mark: ${mark:,.2f} (last recorded)\n"
        f"  Unrealized PnL: ${pos.unrealized_pnl_for(mark):,.2f}"
    )


def trade_risk_value(trade) -> float:
    """Compute the dollar risk of a trade (for display in gate messages).

    Thin alias for this module's :func:`trade_risk`, resolved at call
    time so patching ``telegram_bot.handlers.trade_risk`` keeps changing
    both this value and the entry-gate rejection text built from it.
    """
    return trade_risk(trade)


async def report_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show the paper trading performance report."""
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    view = await _aget_service_read(report_view, service)
    await update.message.reply_text(format_report_message(view))


async def pause_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Block new paper entries; existing positions stay managed."""
    if await _rate_limited(update):
        return

    reason = " ".join(context.args) if context.args else None
    state = request_pause(reason, PAUSE_STATE_PATH)
    if state is None:
        await update.message.reply_text(
            "❌ Could not save the pause state.\n"
            "   Paper trading is unchanged; check the bot logs and retry."
        )
        return

    message = (
        f"⏸ {_execution_mode_label()} trading paused: new entries are "
        "blocked."
    )
    if state.reason:
        message += f"\nReason: {state.reason}"
    if _mode_is_testnet():
        message += (
            "\nExisting positions stay protected by their exchange-side "
            "stop and target; /close keeps working."
        )
    else:
        message += (
            "\nExisting positions are still monitored; SL/TP, trailing "
            "stops and /close keep working."
        )
    await update.message.reply_text(message)


async def _release_testnet_emergency_lock() -> str | None:
    """Release the operator emergency lock only when the account is clean.

    Returns:
        A refusal message when the lock must stay in force, or None when
        there was no lock or it was safely released.
    """
    try:
        service = await _aget_trading_service()
    except ExchangeError:
        return (
            "❌ Resume refused — the testnet backend could not be built, so "
            "the emergency stop stays in place.\n"
            "Check the bot logs and the testnet credentials."
        )
    backend = service.backend
    lock_reason, epoch = await _aget_service_read(
        _emergency_lock_snapshot, service
    )
    if lock_reason is None:
        return None

    # The stop this /resume is about to verify. If the operator engages the
    # stop again while the exchange check runs, the epoch moves and the newer
    # stop must not be released by this older verification.

    try:
        report = await asyncio.to_thread(backend.reconcile_positions)
    except Exception:
        logger.exception("Resume refused: the exchange could not be verified.")
        return (
            "❌ Resume refused — the exchange could not be verified.\n\n"
            "The emergency stop stays in place. No order was sent.\n"
            "Retry once the exchange is reachable."
        )

    problems = await _aget_service_read(
        _resume_problems, service, report=report
    )
    if problems:
        return (
            "❌ Resume refused — the account is not clean.\n\n"
            + "\n".join(f"• {problem}" for problem in problems)
            + "\n\nThe emergency stop stays in place. No order was sent."
        )

    try:
        await asyncio.to_thread(service.clear_emergency_stop, epoch)
    except EmergencyStopChangedError:
        return (
            "❌ Resume refused — the emergency stop changed while the "
            "account was being verified.\n\n"
            "A newer stop was engaged, so the lock stays in place. No order "
            "was sent.\nRun /resume again if that newer stop should be "
            "released."
        )
    except ExchangeStateError:
        return (
            "❌ Resume refused — the emergency stop could not be cleared "
            "on disk.\n"
            "Entries stay blocked. Check the bot logs and retry."
        )
    return None


async def resume_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Allow new paper entries again."""
    if await _rate_limited(update):
        return

    if _mode_is_testnet():
        denial = await _release_testnet_emergency_lock()
        if denial is not None:
            await update.message.reply_text(denial)
            return

    state = clear_pause(PAUSE_STATE_PATH)
    if state is None:
        await update.message.reply_text(
            "❌ Could not save the resume state.\n"
            "   Paper trading is unchanged; check the bot logs and retry."
        )
        return

    await update.message.reply_text(
        f"▶️ {_execution_mode_label()} trading resumed: new entries are "
        "allowed."
    )


async def status_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show operational status: pause, monitor, account and journal."""
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    summary, entries_lock, open_count, closed_count = await _aget_service_read(
        _status_service_snapshot, service
    )
    message = format_status_message(
        execution_mode=settings.EXECUTION_MODE,
        paper_trading=settings.PAPER_TRADING,
        guardian_mode=settings.GUARDIAN_MODE,
        authorization=authorization_status(),
        pause=_paper_pause_state(),
        monitor_status=_monitor_status(),
        monitor_interval=(
            settings.TESTNET_MONITOR_INTERVAL_SECONDS
            if _mode_is_testnet()
            else settings.PAPER_MONITOR_INTERVAL_SECONDS
        ),
        balance=summary.current_balance,
        open_positions=open_count,
        closed_trades=closed_count,
        journal=journal_status(),
        rate_limit_commands=_rate_limit_config.commands_per_window,
        rate_limit_window=_rate_limit_config.window_seconds,
        entries_lock=entries_lock,
    )
    await update.message.reply_text(message)


async def stats_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Show paper trading performance dashboard."""
    # Rate-limit before any service lookup so a throttled request never
    # loads the account or reads its data.
    if await _rate_limited(update):
        return

    service = await _aget_trading_service()
    view = await _aget_service_read(
        stats_view,
        service,
        portfolio_risk_limit=settings.PORTFOLIO_RISK_LIMIT,
        portfolio_exposure_limit=settings.PORTFOLIO_EXPOSURE_LIMIT,
        daily_loss_limit=settings.PORTFOLIO_DAILY_LOSS_LIMIT,
        max_open_positions=settings.PORTFOLIO_MAX_OPEN_POSITIONS,
        max_positions_per_symbol=(
            settings.PORTFOLIO_MAX_POSITIONS_PER_SYMBOL
        ),
        max_exposure_per_symbol=settings.PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL,
        collect_gate_metrics=collect_entry_gate_metrics,
    )
    summary = view.summary
    closed_positions = view.closed_positions
    open_positions = view.open_positions

    # --- Section 1: Account ---
    total_return = view.total_return
    return_str = _format_pnl_value(total_return)
    if total_return > 0:
        return_str = f"+{total_return:.2f}%"
    elif total_return < 0:
        return_str = f"{total_return:.2f}%"

    message = (
        f"📊 Paper Trading Performance\n\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"📋 Account\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"Balance: ${summary.current_balance:,.2f}\n"
        f"Initial: ${summary.initial_balance:,.2f}\n"
        f"Return: {return_str}\n"
        f"Open Positions: {len(open_positions)}\n"
        f"{_unrealized_pnl_display(summary, open_positions, label='Open PnL')}\n"
    )

    if not closed_positions:
        message += "\n📭 No closed trades yet."
        await update.message.reply_text(message)
        return

    # --- Section 2: Overall Performance ---
    overall = view.overall
    message += (
        f"\n\n━━━━━━━━━━━━━━━━━━━\n"
        f"📈 Overall Performance\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"Total Trades: {overall.total_trades}\n"
        f"Win Rate: {overall.win_rate:.1f}%\n"
        f"Wins: {overall.winning_trades}  "
        f"Losses: {overall.losing_trades}  "
        f"Breakevens: {overall.breakeven_trades}\n"
        f"Total PnL: {_format_pnl_value(overall.total_realized_pnl)}\n"
        f"Avg Win: ${overall.average_win:,.2f}\n"
        f"Avg Loss: ${overall.average_loss:,.2f}\n"
        f"Expectancy: {_format_pnl_value(overall.expectancy)}/trade\n"
        f"Largest Win: ${overall.largest_win:,.2f}\n"
        f"Largest Loss: ${overall.largest_loss:,.2f}\n"
    )

    # --- Section 3: Risk Metrics ---
    risk = view.risk
    message += (
        f"\n\n━━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ Risk Metrics\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"Profit Factor: {_format_infnan(risk.profit_factor)}\n"
        f"Win/Loss Ratio: {_format_infnan(risk.win_loss_ratio)}\n"
        f"Payoff Ratio: {_format_infnan(risk.payoff_ratio)}\n"
        f"Avg Trade PnL: {_format_pnl_value(risk.average_trade_pnl)}\n"
        f"Current Streak: {_format_streak(risk.current_streak)}\n"
        f"Max Consec. Losses: {risk.max_consecutive_losses}\n"
    )

    # --- Sections 3b-3f: Entry gate metrics (Sprints 7A-8B) ---
    gate_metrics = view.gate_metrics

    if gate_metrics.portfolio_risk is not None:
        prm = gate_metrics.portfolio_risk
        message += (
            f"\n\n━━━━━━━━━━━━━━━━━━━\n"
            f"📊 Portfolio Risk\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"Current Risk: ${prm.current_risk:,.2f}\n"
            f"Risk Limit: ${prm.risk_limit:,.2f}\n"
            f"Risk Usage: {prm.usage_percent:.1f}%\n"
            f"Remaining: ${prm.remaining:,.2f}\n"
        )

    if gate_metrics.portfolio_exposure is not None:
        em = gate_metrics.portfolio_exposure
        message += (
            f"\n\n━━━━━━━━━━━━━━━━━━━\n"
            f"📊 Portfolio Exposure\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"Current Exposure: ${em.current_exposure:,.2f}\n"
            f"Exposure Limit: ${em.exposure_limit:,.2f}\n"
            f"Exposure Usage: {em.usage_percent:.1f}%\n"
            f"Remaining: ${em.remaining:,.2f}\n"
        )

    if gate_metrics.symbol_concentration is not None:
        concentration_report = gate_metrics.symbol_concentration
        message += (
            f"\n\n━━━━━━━━━━━━━━━━━━━\n"
            f"🧲 Symbol Concentration\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
        )
        if not concentration_report:
            message += "No open positions.\n"
        for cm in concentration_report:
            message += f"{cm.symbol}:\n"
            if cm.max_positions > 0:
                message += (
                    f"   Positions: {cm.open_positions} / "
                    f"{cm.max_positions}\n"
                )
            if cm.exposure_limit > 0:
                message += (
                    f"   Exposure: ${cm.symbol_exposure:,.2f} / "
                    f"${cm.exposure_limit:,.2f} "
                    f"({cm.exposure_usage_percent:.1f}%)\n"
                )

    if gate_metrics.daily_loss is not None:
        daily_metrics = gate_metrics.daily_loss
        if daily_metrics.day_unmeasurable:
            daily_status = (
                "⛔ Open positions could not be read — new trades halted."
            )
        elif daily_metrics.unpriced_symbols:
            daily_status = (
                "⛔ Open position has no market mark — new trades halted "
                "until it can be priced."
            )
        elif daily_metrics.breached:
            daily_status = "⛔ Brake active — new trades halted until tomorrow."
        else:
            daily_status = "✅ New trades allowed."
        message += (
            f"\n\n━━━━━━━━━━━━━━━━━━━\n"
            f"🚦 Daily Risk\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"Day: {daily_metrics.day}\n"
            f"Today's Realized PnL: "
            f"{_format_pnl_value(daily_metrics.realized_pnl_today)}\n"
            f"Open Unrealized PnL: "
            f"{_format_pnl_value(daily_metrics.open_unrealized_pnl)}\n"
            f"Day Loss: {_format_pnl_value(daily_metrics.day_loss)}\n"
            f"Daily Loss Limit: ${daily_metrics.loss_limit:,.2f}\n"
            f"Loss Usage: {daily_metrics.loss_usage_percent:.1f}%\n"
            f"Remaining Budget: ${daily_metrics.remaining_budget:,.2f}\n"
            f"Status: {daily_status}\n"
        )

    if gate_metrics.max_open_positions is not None:
        mop_metrics = gate_metrics.max_open_positions
        message += (
            f"\n\n━━━━━━━━━━━━━━━━━━━\n"
            f"📊 Max Open Positions\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"Current Open Positions: {mop_metrics.current_open_positions}\n"
            f"Limit: {mop_metrics.limit}\n"
            f"Capacity Used: {mop_metrics.usage_percent:.1f}%\n"
            f"Remaining: {mop_metrics.remaining}\n"
            f"Status: {mop_metrics.status}\n"
        )

    # --- Section 4: Per Symbol ---
    symbol_groups = view.symbol_groups
    message += "\n\n━━━━━━━━━━━━━━━━━━━\n📎 Per Symbol\n━━━━━━━━━━━━━━━━━━━\n"
    for sp in symbol_groups:
        pf_str = _format_infnan(sp.profit_factor)
        message += (
            f"{sp.symbol}: {sp.total_trades} trades, "
            f"{sp.winning_trades}W {sp.losing_trades}L "
            f"{sp.breakeven_trades}B, "
            f"WR {sp.win_rate:.1f}%, "
            f"PnL {_format_pnl_value(sp.total_pnl)}, "
            f"PF {pf_str}\n"
        )

    # --- Section 5: Recent Trades ---
    recent = view.recent_trades
    message += "\n\n━━━━━━━━━━━━━━━━━━━\n📜 Recent Trades (last 10)\n━━━━━━━━━━━━━━━━━━━\n"
    for pos in recent:
        label = _format_pnl_label(pos)
        entry_str = f"${pos.entry_price:,.2f}" if pos.entry_price else "N/A"
        exit_str = f"${pos.exit_price:,.2f}" if pos.exit_price else "N/A"
        date_str = paper_exit_date(pos, format="%Y-%m-%d")
        message += (
            f"{pos.symbol:<6} {pos.side.value:<6} "
            f"Entry {entry_str:<10} Exit {exit_str:<10} "
            f"Qty {pos.quantity:<6} "
            f"PnL {_format_pnl_value(pos.realized_pnl):<10} "
            f"{label:<9} {date_str}\n"
        )

    await update.message.reply_text(message)
