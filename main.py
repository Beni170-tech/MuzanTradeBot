#!/usr/bin/env python3
"""
MuzanTradeBot - Professional Telegram Crypto Trading Assistant
Version: 0.1.0
Mode: Guardian Mode
"""

__version__ = "0.1.0"
__mode__ = "Guardian Mode"

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from config.settings import settings, validate_settings


def main():
    """Entry point for MuzanTradeBot."""
    print("---------------------------------")
    print(f"MuzanTradeBot v{__version__}")
    print("Security Foundation Ready")
    print(f"Guardian Mode: {settings.GUARDIAN_MODE}")
    print(f"Paper Trading: {settings.PAPER_TRADING}")
    print("---------------------------------")

    # Validate risk-related configuration (Milestone M-A). Errors block
    # startup; warnings make disabled safety features visible. Values are
    # never printed, only setting names and the reason.
    issues = validate_settings()
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        print("\n[ERROR] Invalid configuration; refusing to start.")
        for issue in errors:
            print(f"  {issue.format()}")
        sys.exit(1)
    for issue in issues:
        if issue.severity == "warning":
            print(f"[WARN] {issue.format()}")

    # Validate execution mode safety (Sprint 10.2)
    # An invalid or inconsistent execution mode must not start the bot.
    # This uses the existing settings safety check; it does not enable
    # any live trading behavior.
    if not settings.execution_mode_is_safe_for_current_intent():
        print("\n[ERROR] Execution mode configuration is not safe to start.")
        print(f"  EXECUTION_MODE: {settings.EXECUTION_MODE}")
        print(f"  PAPER_TRADING: {settings.PAPER_TRADING}")
        print("  Valid modes: PAPER, TESTNET (TESTNET requires PAPER_TRADING=false)")
        print("  Fix EXECUTION_MODE in your .env file (default is PAPER).")
        sys.exit(1)

    if settings.is_testnet_mode():
        # TESTNET routes the Telegram analysis/close flow to real orders on
        # the Binance USDⓈ-M Futures testnet. This notice states that plainly
        # and names the two safety properties an operator must know before
        # the first order: positions are protected exchange-side, and no
        # paper trading happens in this mode.
        print(
            "[INFO] EXECUTION_MODE=TESTNET: /analyze and /close execute "
            "orders on the Binance USDⓈ-M Futures TESTNET. Paper trading is "
            "disabled and its state file is not used."
        )
        print(
            "[INFO] New positions get exchange-side stop-loss and "
            "take-profit orders; an unconfirmed protection blocks new "
            "entries."
        )
        print(
            "[INFO] Real-money LIVE execution remains unavailable."
        )

    # Validate Telegram token
    if not settings.TELEGRAM_BOT_TOKEN:
        print("\n[ERROR] TELEGRAM_BOT_TOKEN is not set.")
        print("Please add it to your .env file.")
        print("See .env.example for reference.")
        sys.exit(1)

    # Warn (never crash) when the allowlist is empty: the bot then runs
    # locked and answers every update with a denial notice.
    from telegram_bot.auth import parse_allowlist

    if not parse_allowlist(settings.TELEGRAM_ALLOWED_CHAT_IDS):
        print(
            "[WARN] TELEGRAM_ALLOWED_CHAT_IDS: empty; every Telegram "
            "command will be denied."
        )

    # Report the persisted pause control state at startup. This is
    # read-only: it never resumes trading and never rewrites the control
    # file. Unreadable state is reported as blocked, matching the
    # fail-closed behaviour of the pause module.
    from trader.paper.pause import read_pause_state

    pause_state = read_pause_state()
    if pause_state.degraded:
        print(
            "[WARN] Paper pause state is unreadable; new paper entries are "
            "BLOCKED because the pause state cannot be trusted."
        )
    elif pause_state.paused:
        reason = (
            f" (reason: {pause_state.reason})" if pause_state.reason else ""
        )
        print(
            f"[WARN] Paper trading is manually PAUSED; new entries are "
            f"blocked{reason}."
        )
    else:
        print("[INFO] Paper trading is not manually paused.")

    # Start Telegram bot
    print("\nStarting Telegram bot...")
    from telegram_bot.bot import run_bot
    run_bot()


if __name__ == "__main__":
    main()
