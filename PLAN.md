# MuzanTradeBot — Current-State Audit and Development Plan

Date: 2026-12-24
Mode: audit followed by approved Phase 0 state-load hardening
Branch: `ruflo-migration-recovery`
HEAD: `115a8c675685c0cc272364ec86a4d566f04f7287`
Remote baseline: `origin/master` at `0ea7ba860429bb73c2d6cba991a4682a348eb222`

## 1. Scope of this first pass

Read the repository instructions and source to establish what is actually present, then run
the existing test suite. No project code, configuration, tests, or documentation were changed
in that first read-only pass except this `PLAN.md`. No commits or pushes were made. The
pre-existing untracked `.omo/` directory and `HANDOVER.md` were left untouched.

Status update after owner approval (2026-12-24): Phase 0 was approved only for the two
`ExchangeStateStore.load()` defects described in section 3. Those two defects are fixed and
covered by regression tests; see section 5. The other original Phase 0 item (directory fsync)
was not approved in this pass and remains open. No commits or pushes were made.

Test command (Python 3.12 in a disposable environment):

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR="$RUN_TMP" \
  pytest -q -p no:cacheprovider
```

Result: **2510 passed in 11.41s, exit code 0**. No failures, errors or skips were reported.
The suite has 94 test files and 1694 declared `test_*` functions before parametrization.

No live exchange or market network calls were made. No credentials were read or requested.

## 2. What is done (verified in the current tree)

The working tree contains a substantial implementation. The following areas are implemented
and covered by passing tests:

### Configuration, execution-mode safety, and startup

- `PAPER` is the default execution mode; `TESTNET` requires explicit configuration and
  `PAPER_TRADING=false`; unknown modes and `LIVE` are refused.
- Startup validates risk settings and refuses malformed or unsafe configuration without
  printing secret values (`main.py`, `config/settings.py`).
- The Binance client only permits `https://testnet.binancefuture.com`; there is no live
  trading backend (`trader/exchange/binance_futures.py`, `trader/exchange/backend.py`).
- Relevant tests include `tests/test_execution_mode.py`, `tests/test_execution_mode_safety.py`,
  `tests/test_exchange_mode_selection.py`, `tests/test_settings_validation.py`, and
  `tests/test_settings_defaults.py`.

### Guardian Mode, risk, and paper trading

- Paper account model, position sizing, stop-loss/take-profit enforcement, trailing stops,
  marks and mark-freshness checks, manual-close validation, and persistent account storage.
- Portfolio risk, exposure, daily-loss, maximum-open-position, per-symbol concentration,
  and correlation gates.
- Pause/resume control is persisted, atomic, and fail-closed on unreadable state.
- Background paper monitor updates marks and closes positions; manual closes and monitor
  actions are test-covered.
- Relevant tests include `tests/test_paper_account.py`, `tests/test_paper_sizing.py`,
  `tests/test_paper_sl_tp.py`, `tests/test_paper_trailing.py`, `tests/test_entry_gates.py`,
  `tests/test_paper_monitor.py`, `tests/test_paper_pause.py`, `tests/test_paper_storage.py`,
  and `tests/test_manual_close_validation.py`.

### Market analysis, decisions, and backtesting

- CoinGecko hourly history and current-price helpers with validation.
- Technical indicators, trading decision engine, strategy parameters, and immutable trading
  policy/risk-profile binding.
- Backtest replay, execution, costs/slippage, sensitivity, out-of-sample validation with
  embargo, reports, analytics, and service orchestration.
- Relevant tests include the `tests/test_backtest_*.py` suites, `tests/test_indicators.py`,
  `tests/test_analyzer.py`, `tests/test_decision_engine.py`, and `tests/test_trading_policy.py`.

### Telegram, dashboard, alerts, and journal

- Telegram allowlist authorization gate, per-chat command rate limiting, command handlers,
  `/status`, `/settings`, `/report`, and mode-aware responses.
- Structured, rotating trade journal with fsync and fail-soft writes; alerts manager and
  notifier.
- Relevant tests include `tests/test_telegram_auth.py`, `tests/test_telegram_rate_limit.py`,
  `tests/test_settings_command.py`, `tests/test_status_command.py`, `tests/test_alerts_*.py`,
  and `tests/test_trade_journal.py`.

### Binance Futures TESTNET execution layer

- HMAC-signed testnet REST client, symbol filters and quantity/price rounding, market entry
  and reduce-only close orders, and deterministic client order IDs.
- Conditional protective orders use the Algo Service (`/fapi/v1/algoOrder` and related
  endpoints) with duplicate submission prevention.
- Persisted submission ledger and exchange snapshot, restart recovery, reconciliation of
  uncertain orders, protective-order confirmation, fail-closed symbol/account blocks, and an
  operator emergency stop.
- Background testnet reconciliation monitor and Telegram integration.
- Relevant tests include `tests/test_exchange_execution_safety.py`,
  `tests/test_binance_futures_client.py`, `tests/test_binance_futures_backend.py`,
  `tests/test_binance_algo_orders.py`, `tests/test_binance_exchange_auth.py`,
  `tests/test_emergency_stop.py`, `tests/test_testnet_monitor.py`, and
  `tests/test_telegram_testnet_integration.py`.

### Documentation and review artifacts

- `README.md` documents commands, configuration, mode behavior, safety controls, and state
  files.
- `artifacts/EXCHANGE_RECOVERY_RUNBOOK.md` documents recovery blocks and operator steps.
- `artifacts/TASK35_REVIEW.md`, `TASK36_REVIEW.md`, and `TASK38_ALGO_MIGRATION.md` are
  historical review bundles, not current test results. The Task 38 report records known risk
  items from its point in time; current code must be checked before treating any listed item
  as an open defect.

## 3. Broken or defective items found

### P1 — FIXED: `ExchangeStateStore.load()` failed open on an empty/whitespace state file

Evidence:

- `trader/exchange/state.py` lines 133-139 state that only a missing file yields an empty
  snapshot and any other problem raises `ExchangeStateError`.
- Lines 151-156 use `json.loads(raw) if raw.strip() else {}`, so an existing zero-byte or
  whitespace-only file is accepted as `{}`.
- A direct read-only check with `ExchangeStateStore` confirmed that files containing `""`,
  `"  \n"`, and `"{}"` all load as an empty `ExchangeStateSnapshot()` without raising.
- Existing coverage only exercises malformed non-empty JSON
  (`tests/test_exchange_execution_safety.py:675`, `test_unreadable_state_file_blocks_startup`).

Impact: a crash or external truncation that leaves `logs/exchange_state.json` empty would
silently discard the submission ledger, tracked positions, protective-order records, and
safety blocks. That contradicts the module's documented duplicate-prevention and fail-closed
contract.

Related question to settle: `data.get("version", STATE_VERSION)` at line 163 also accepts a
JSON object with no `version`. If no legacy unversioned format is supported, this should be
required explicitly; otherwise document why it is accepted.

Resolution (2026-12-24): `load()` now raises `ExchangeStateError` when an existing file is
empty or contains only whitespace; a missing file still returns an empty
`ExchangeStateSnapshot` for a normal first run. The loader now also requires an explicit
`version` key and rejects a JSON object without one. Regression tests in
`tests/test_exchange_execution_safety.py` cover the missing file, empty and whitespace-only
files, and a missing `version`.

### P1 — OPEN (not approved in this pass): Exchange state writes claim directory fsync but do not perform it

Evidence:

- The module docstring at `trader/exchange/state.py` lines 18-20 says the parent directory
  is fsynced after the atomic rename.
- `_atomic_write_text` at lines 79-107 flushes/fsyncs the temporary file and calls
  `os.replace`, but never opens or fsyncs the parent directory.
- By contrast, `trader/paper/storage.py` lines 380-455 implement `_sync_directory` and call
  it after replace; tests in `tests/test_paper_storage_validation.py:570-667` verify that
  ordering.
- Existing exchange-state tests do not verify directory fsync behavior.

Impact: on a forced crash or power loss, the rename may not be durable even though the write
claims to be atomic and durable. The previous state file can remain after restart, or the
new file's directory entry can be lost.

### Historical artifact discrepancies (not counted as open defects)

The Task 38 report lists Task 37 F1 and F4 as unresolved risks. Inspection of current code
shows that `_cancel_protection()` (`trader/exchange/backend.py:1611-1747`) now marks a
failed or unconfirmed cancellation as unconfirmed, blocks the symbol, and only reports both
legs cancelled when both are positively inactive. `_neutralise_symbol()`
(`trader/exchange/backend.py:2647-2815`) and the `-2011`/`-2013` mapping in
`trader/exchange/binance_futures.py` also handle the previously described not-found path.

Verification update (2026-12-24): the current test suite covers these paths (Task 42 tests
19-23 for failed/partial cancellation, Task 43 tests 24-26 for not-found/no-client-id
recovery, and F4a/F4b/F4c/F5 tests for `-2011` history evidence, timed-out close settlement,
protective timeout resolution, and pending-close cleanup). The handover's protective-order
reconciliation issue is therefore addressed in the current code and passing tests, subject
to the unverified real-TESTNET limitation in section 4.

## 4. Not verified / remaining risks

1. **No real TESTNET exercise.** All exchange tests use fake transports. Real Binance
   Futures testnet behavior, actual Algo Service responses, server-side symbol filters,
   rate limits, and live timing have not been verified. This is the main gap between the
   passing suite and production confidence. Any future testnet validation requires an owner
   decision and owner-provided testnet credentials; never ask for or commit secrets.
2. **No live-money execution.** This appears intentional. Live trading requires explicit
   owner authorization and is not implemented.
3. **No CI or lint gate.** There is no `.github/` workflow, lint configuration, or static
   type-check configuration in the repository. The suite passes locally but is not enforced
   automatically.
4. **Strategy evidence.** Backtest mechanics and unit tests pass, but there is no proof of
   live profitability or edge robustness. Any performance claims require documented
   out-of-sample evidence and realistic cost assumptions.
5. **Network integration.** CoinGecko and Binance network failure behavior is exercised
   through fakes; real endpoint availability, rate limits, and response drift still need
   controlled verification when the owner authorizes it.

## 5. Proposed development plan (subject to owner approval)

Work should proceed in small, verified increments. Keep at most two agents active, with only
one editing the working tree at a time; run an independent review as the second agent when a
change is ready.

### Phase 0 — Fix persistence safety defects (highest priority)

Status (2026-12-24): partially implemented. The owner approved only the two
`ExchangeStateStore.load()` defects; those are fixed and tested. Directory fsync remains
open and was not changed in this pass.

Completed (approved subset):

- `ExchangeStateStore.load()` rejects an existing empty or whitespace-only file with
  `ExchangeStateError`; a missing file still returns an empty snapshot.
- An absent `version` is no longer legal: the loader requires an explicit `version` field
  and rejects its absence with `ExchangeStateError`.
- Focused regression tests were added in `tests/test_exchange_execution_safety.py` for a
  missing file (normal first run), empty and whitespace-only files, and a missing `version`.
- Full suite re-run after the change: **2514 passed, exit code 0** (baseline before the
  change: 2510 passed).

Remaining (not approved in this pass):

- Add directory fsync after `os.replace` using the existing paper-storage durability pattern,
  including platform/unsupported-fsync handling consistent with that module.
- Add focused tests that a successful save fsyncs the file, replaces, then fsyncs the parent
  directory, and that directory-fsync failure is surfaced/blocked according to the chosen
  contract.

Acceptance criteria for the approved subset are met: both documented load failure cases
raise rather than yielding an empty snapshot, and all 2514 tests pass. Directory-fsync
ordering and failure tests remain outstanding.

### Phase 1 — Independent safety and security audit

Scope: review credential handling/logging, request signing, path/state validation, fail-closed
behavior of every persisted state file, Telegram authorization/rate-limit boundaries, and
error paths that could cause duplicate or unprotected orders. Produce a findings report with
severity and concrete reproduction evidence. Fix confirmed issues only after review.

Acceptance criteria: no unresolved high-severity credential or order-safety finding; every
accepted fix has regression tests and a passing full suite.

### Phase 2 — Controlled TESTNET verification (owner decision required)

Only after explicit owner approval and with the owner's own local testnet configuration:
verify a minimal entry, protective-order placement, restart reconciliation, close, monitor
cycle, and emergency-stop behavior against the real testnet. Record evidence without
committing credentials or secrets. Until approved, keep this repository in PAPER mode and do
not request keys.

### Phase 3 — Data and strategy validation

Review CoinGecko request handling (failure, retry, stale data) and produce reproducible
backtest/out-of-sample evidence for the trading policy. Do not claim profitability without
documented results. Address any identified gaps with focused tests.

Acceptance criteria: documented failure modes and validation results, with reproducible
commands and no unsupported performance claims.

### Phase 4 — Operational readiness

Add only what is justified by owner needs: CI test enforcement, lint/type-check configuration
if desired, operator deployment/runbook details, monitoring/health expectations, and release
checklist. Keep PAPER as the default and preserve all explicit approval gates for live or
testnet execution.

Acceptance criteria: an operator can verify configuration, run the suite, understand active
blocks, and follow documented recovery steps without editing state files by hand.

## 6. Approval gate

This first job is complete with this plan. No implementation changes have been made. I will
wait for owner approval or priority changes before starting Phase 0. No commits, pushes,
credential requests, or live/testnet orders will be performed without explicit approval.
