"""
MuzanTradeBot - Bot Initialization
Sets up the Telegram Application and registers handlers.
"""

import logging
import sys

from telegram.ext import Application, CommandHandler

from config.settings import settings
from telegram_bot.auth import (
    authorization_status,
    install_authorization_gate,
)
from telegram_bot.handlers import (
    PaperStateUnreadable,
    bind_monitor_status_provider,
    start,
    help_command,
    ping,
    version,
    analyze,
    paper_command,
    positions_command,
    history_command,
    close_command,
    emergency_stop_command,
    pause_command,
    report_command,
    resume_command,
    stats_command,
    status_command,
    settings_command,
)
from trader.exchange.monitor import TestnetPositionMonitor
from trader.paper.monitor import PaperPositionMonitor

logger = logging.getLogger(__name__)

# Module-level monitors so they can be referenced by run_bot() for shutdown.
_paper_monitor: PaperPositionMonitor | None = None
_testnet_monitor: TestnetPositionMonitor | None = None


def _monitor_status() -> str:
    """Report whether the monitor for the active mode is running."""
    monitor = (
        _testnet_monitor if settings.is_testnet_mode() else _paper_monitor
    )
    if monitor is None:
        return "disabled"
    return "running" if monitor.is_running else "stopped"


# Let /status report the monitor this module owns.
bind_monitor_status_provider(_monitor_status)


async def _error_handler(update, context) -> None:
    """Reply when a handler fails; never claim an action succeeded.

    A known state problem is explained in plain language. Anything else
    gets a neutral notice, because the failed command may or may not have
    changed in-memory state — the user is told to check, not to retry
    blindly.
    """
    error = context.error
    logger.error("Telegram command failed: %s", error, exc_info=error)

    if isinstance(error, PaperStateUnreadable):
        text = f"⚠️ {error}"
    else:
        text = (
            "⚠️ That command failed unexpectedly.\n"
            "   No completed trading action is reported.\n"
            "   Check /status and the bot logs before retrying."
        )

    message = getattr(update, "effective_message", None) if update else None
    reply = getattr(message, "reply_text", None)
    if callable(reply):
        try:
            await reply(text)
        except Exception:
            logger.warning(
                "Could not send the command-failure notice.", exc_info=True
            )


def build_application() -> Application:
    """Build and configure the Telegram Application."""
    app = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()

    # Access control first: no command or callback runs for an update
    # that is not on the allowlist. With no configured ids the bot stays
    # locked, which is the safe default.
    install_authorization_gate(app)
    logger.info(
        "Telegram authorization: %s.", authorization_status()
    )

    # Register command handlers
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("ping", ping))
    app.add_handler(CommandHandler("version", version))
    app.add_handler(CommandHandler("analyze", analyze))
    app.add_handler(CommandHandler("paper", paper_command))
    app.add_handler(CommandHandler("positions", positions_command))
    app.add_handler(CommandHandler("history", history_command))
    app.add_handler(CommandHandler("close", close_command))
    app.add_handler(CommandHandler("emergency_stop", emergency_stop_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(CommandHandler("report", report_command))
    app.add_handler(CommandHandler("pause", pause_command))
    app.add_handler(CommandHandler("resume", resume_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("settings", settings_command))

    # Fail visibly, never silently: without this, an unexpected error
    # leaves the user with no reply at all and no idea whether an action
    # happened.
    app.add_error_handler(_error_handler)

    logger.info("Telegram application built successfully.")
    return app


def _build_paper_monitor() -> PaperPositionMonitor | None:
    """Build the background paper position monitor when configured.

    Returns None when paper trading is disabled or when the monitor
    interval is not positive.
    """
    if not settings.PAPER_TRADING:
        logger.info("Paper trading disabled; background monitor not started.")
        return None

    interval = settings.PAPER_MONITOR_INTERVAL_SECONDS
    if interval <= 0:
        logger.info(
            "PAPER_MONITOR_INTERVAL_SECONDS <= 0; background monitor disabled."
        )
        return None

    from telegram_bot.handlers import _get_paper_service, _get_alert_manager

    service = _get_paper_service()
    alerts = _get_alert_manager()
    monitor = PaperPositionMonitor(service, alerts, interval_seconds=interval)
    return monitor


def _build_testnet_monitor() -> TestnetPositionMonitor | None:
    """Build the TESTNET reconciliation monitor when TESTNET is selected.

    Returns None in PAPER mode, when PAPER_TRADING is on (an unsafe
    combination the configuration check already refuses), or when the
    interval is not positive. A testnet service that cannot be built (for
    example missing credentials) leaves the monitor off; commands report
    that honestly and no paper fallback is used.
    """
    if not settings.is_testnet_mode():
        return None
    if settings.PAPER_TRADING:
        logger.error(
            "TESTNET monitor not started: PAPER_TRADING is true, so the "
            "configuration is inconsistent."
        )
        return None

    interval = settings.TESTNET_MONITOR_INTERVAL_SECONDS
    if interval <= 0:
        logger.info(
            "TESTNET_MONITOR_INTERVAL_SECONDS <= 0; testnet monitor "
            "disabled."
        )
        return None

    from telegram_bot.handlers import _get_alert_manager, _get_testnet_service

    try:
        service = _get_testnet_service()
    except Exception:
        logger.exception(
            "TESTNET monitor not started: the testnet service could not be "
            "built. New entries stay blocked until it can be."
        )
        return None

    # Reuse the same alert manager and ALERTS_ENABLED gate as every other
    # alert. Alerts only report what reconciliation already found.
    alerts = _get_alert_manager()
    return TestnetPositionMonitor(
        service, interval_seconds=interval, alert_manager=alerts
    )


async def _start_paper_monitor(application) -> None:
    """Start the background monitor(s) from PTB's async post_init hook.

    PTB calls this on the polling event loop, so the monitor task is
    created on the same loop that serves Telegram updates. If startup
    fails, clear any partial running state before re-raising so the bot
    does not continue with a monitor that appears alive but has no task.

    Only one mode is ever active: in PAPER mode the paper monitor is
    built and the testnet monitor is None; in TESTNET mode the opposite
    holds.
    """
    monitor = _paper_monitor
    if monitor is not None:
        try:
            monitor.start()
        except Exception:
            monitor.stop()
            logger.exception(
                "Paper position monitor failed to start; aborting startup "
                "rather than running without background position protection."
            )
            raise
        logger.info("Background paper position monitor started.")

    testnet = _testnet_monitor
    if testnet is not None:
        try:
            testnet.start()
        except Exception:
            testnet.stop()
            logger.exception(
                "Testnet position monitor failed to start; aborting "
                "startup rather than running without background "
                "reconciliation."
            )
            raise
        logger.info("Background testnet position monitor started.")


async def _shutdown_paper_monitor(application) -> None:
    """Cancel and await the monitors from PTB's post_shutdown hook.

    python-telegram-bot calls ``post_shutdown`` while the polling event
    loop is still open and closes the loop only afterwards. Awaiting
    ``aclose()`` here guarantees the monitor task is finished rather than
    left pending for the loop to destroy.
    """
    if _paper_monitor is not None:
        try:
            await _paper_monitor.aclose()
        except Exception:
            logger.exception(
                "Paper position monitor shutdown failed; the monitor task "
                "may still be pending."
            )

    if _testnet_monitor is not None:
        try:
            await _testnet_monitor.aclose()
        except Exception:
            logger.exception(
                "Testnet position monitor shutdown failed; the monitor "
                "task may still be pending."
            )


def run_bot() -> None:
    """Start the Telegram bot with polling."""
    global _paper_monitor, _testnet_monitor

    app = build_application()

    # PTB calls post_init on the polling event loop. Starting the monitor
    # there binds its task to the same loop that serves Telegram updates.
    app.post_init = _start_paper_monitor

    # PTB runs this hook on the still-open polling loop immediately before
    # it closes that loop, so the monitor can be cancelled and awaited.
    app.post_shutdown = _shutdown_paper_monitor

    # Build the monitor when configured; it is started by post_init.
    # An unreadable account state stops startup: running without the
    # account (or with an invented one) is not acceptable for a trading
    # product.
    try:
        _paper_monitor = _build_paper_monitor()
    except PaperStateUnreadable as exc:
        print("\n[ERROR] Paper account state is unreadable; refusing to start.")
        print(f"  {exc}")
        sys.exit(1)

    # Only one of the two is ever built: _build_testnet_monitor returns
    # None outside TESTNET mode, and _build_paper_monitor returns None when
    # PAPER_TRADING is false, which TESTNET requires.
    try:
        _testnet_monitor = _build_testnet_monitor()
    except Exception:
        logger.exception(
            "Testnet position monitor could not be built; commands still "
            "report honestly and nothing falls back to paper."
        )
        _testnet_monitor = None

    print("Bot application created.")
    print("Starting polling...")

    try:
        app.run_polling(drop_pending_updates=True)
    finally:
        # Fallback for paths where post_shutdown did not run. This is a
        # no-op when the hook above already stopped the monitor, and it is
        # safe to call after PTB has closed the loop.
        if _paper_monitor is not None:
            _paper_monitor.stop()
            logger.info("Background paper position monitor stopped during shutdown.")
        if _testnet_monitor is not None:
            _testnet_monitor.stop()
            logger.info(
                "Background testnet position monitor stopped during shutdown."
            )

    print("Polling stopped.")