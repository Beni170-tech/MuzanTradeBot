# Operator Operations and Release Guide

This guide covers deploying and checking the bot as it exists today. It
does not add live execution: `EXECUTION_MODE=PAPER` is the default, and
real-money LIVE trading is unavailable.

## Deployment

Requirements: Python 3.12 and the dependencies in `requirements.txt`.
The repository does not ship a container or service-manager unit; run
`main.py` as a long-lived process under the operator's own supervisor.

1. Create the virtual environment and install runtime dependencies, then
   copy `.env.example` to `.env`. Add only the configuration needed for
   the selected mode. Never commit `.env` or print its secret values.
2. Keep the default PAPER configuration for a normal deployment:

   ```dotenv
   EXECUTION_MODE=PAPER
   PAPER_TRADING=true
   TELEGRAM_BOT_TOKEN=<bot token>
   TELEGRAM_ALLOWED_CHAT_IDS=<operator user or chat id>
   ```

   An empty allowlist starts the bot locked and denies every command.
3. Start the process from the repository root with `python main.py`.
   Startup validates configuration before Telegram polling begins and
   exits non-zero with variable names and reasons when configuration is
   invalid. It warns about disabled limits, a missing allowlist or an
   unreadable/paused paper control file.
4. Keep `logs/` writable and private, and run one bot process for a given
   `logs/` directory. The repository has no built-in single-instance
   lock.

`EXECUTION_MODE=TESTNET` is a separate, explicit mode for Binance USD-M
Futures testnet. It requires `PAPER_TRADING=false`, dedicated
`BINANCE_TESTNET_API_KEY` / `BINANCE_TESTNET_API_SECRET` credentials,
and owner approval before use. It never uses paper state and never routes
to a live exchange endpoint. Do not enable it merely to bypass a paper
or testnet block.

## Verify Configuration and the Runtime

- `/settings` shows mode, limits and access state without credentials.
- `/status` is the operational health view. On a normal PAPER run check:
  - Execution Mode is `PAPER`, Paper Trading is `Enabled`, Guardian Mode
    is `Active`, and Authorization reports the configured authorized IDs
    (or `locked` if none are configured).
  - New Entries is `Allowed`, unless an operator pause is intentional.
    `Paused` is an intentional block. `BLOCKED` reports an unreadable
    pause control; fix the control as described in the README, then use
    `/resume`.
  - Monitor is `Running` at the configured interval. `Stopped` or
    `Unknown` means automatic position checks are not running and needs
    operator investigation. `Disabled` is intentional only when the
    interval is configured to `<= 0`.
  - The paper balance, open/closed counts and journal details are
    present. Journal errors appear as `Last Error`; the journal is
    fail-soft, so an error does not authorize ignoring a failed write.
  - The command rate-limit line matches the configured policy.
- In TESTNET, an emergency stop is shown under New Entries. Only a
  successful exchange verification can clear it through `/resume`; the
  account must also pass the resume checks.
- `/report` checks paper performance accounting: account balance and
  return, all-time, today, last seven days and by-symbol results. Its
  paper-only footer must be present. `No trades closed.` is normal for a
  new account; this report is not a runtime-health signal.
- `/ping` checks that Telegram polling and command handling are alive.
  There is no TCP/HTTP health endpoint; use `/status` for component
  health.

## Failure Handling

### Market data and analysis

Market and historical data are requested from CoinGecko with a 10-second
timeout. There is no local price or candle cache and no automatic retry:
a failed request is reported as unavailable rather than replaced with
entry prices, old candles or another symbol's data.

- A failed current quote returns no price. `/analyze` reports the missing
  quote and does not place a trade; the background monitor skips that
  symbol's positions for the cycle and retries on the next cycle.
- A failed historical request makes `/analyze` return its unavailable
  placeholder with signal `WAIT` and confidence `0`.
- Backtests report provider failures and HTTP 429 rate limits as errors.
  Wait before retrying and avoid burst requests. These failures never
  modify the paper or exchange account.

### Paper pause or journal state

A missing `logs/paper_pause.json` means no pause was requested. Corrupt
JSON or an unexpected shape blocks new paper entries rather than
resuming. Follow the README pause-state instructions to restore the
control file, then use `/resume`. Existing positions continue to be
monitored and `/close` still works.

A journal write failure is reported by `/status` as `Last Error`. Check
the `logs/` permissions and free space; the trade journal does not place
or recover orders.

### Exchange blocks and unresolved orders

For TESTNET, read the active state without editing it and follow the
[exchange recovery runbook](../artifacts/EXCHANGE_RECOVERY_RUNBOOK.md).
In particular:

- Do not delete or hand-edit `logs/exchange_state.json` to clear a
  block, and do not cancel protective orders manually to make a block
  disappear.
- Account and symbol blocks clear only when reconciliation obtains
  positive exchange evidence. Restarting triggers startup
  reconciliation; the TESTNET monitor also reconciles periodically.
- If TESTNET configuration or credentials are invalid, the monitor may
  not start. `/status` shows the monitor state and `/settings` shows the
  redacted mode/configuration. Check process logs and local credential
  presence without pasting secrets into chat or logs.
- `/emergency_stop` is TESTNET-only and blocks new entries immediately.
  Existing exchange-side protective orders remain in place. `/resume`
  releases the stop only after a clean exchange verification.

## Release Checklist

Use this checklist before handing a build to an operator.

- [ ] `git status` shows no `.env`, keys, logs or state files staged;
      review the diff for accidental secrets.
- [ ] Run the full suite from the repository root:

  ```bash
  python -m pytest -q -p no:cacheprovider
  ```

- [ ] Confirm the Tests workflow in `.github/workflows/tests.yml` passes
      for the pushed branch before release when a remote CI system is
      available.
- [ ] Confirm PAPER is still the documented/default mode and that no
      live endpoint or live order path was added.
- [ ] Confirm `/status` reports Monitor `Running` (or an intentional
      `Disabled` setting), entries in the intended state, and no
      journal error after a PAPER smoke run.
- [ ] Confirm `/report` accounting matches the expected paper account
      and shows the paper-only footer.
- [ ] For a TESTNET release, record explicit owner approval, confirm
      only dedicated testnet credentials are configured, test with
      non-production size, verify protective orders, restart recovery,
      close handling, monitor reconciliation and emergency stop, and
      attach evidence without secrets. Any block that does not clear
      after documented recovery remains a release blocker; do not edit
      state files to force it.
- [ ] Record the deployed revision and operator contact for escalation.
      To roll back, stop the bot and deploy the previous working
      revision; preserve `logs/` and investigate any exchange blocks
      using the recovery runbook rather than deleting state.
