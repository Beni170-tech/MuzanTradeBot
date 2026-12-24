# MuzanTradeBot — Current-State Audit and Development Plan

Date: 2026-12-24
Mode: audit followed by approved Phase 0 persistence hardening
Branch: `agent-work`
Audit baseline HEAD: `115a8c675685c0cc272364ec86a4d566f04f7287`
Current HEAD: `01b9672` (`Phase 0: fsync exchange state directory`); Phase 1,
Phase 3 and Phase 4 changes remain uncommitted in the working tree as of
2026-12-24.
Remote baseline: `origin/master` at `0ea7ba860429bb73c2d6cba991a4682a348eb222`

## 1. Scope of this first pass

Read the repository instructions and source to establish what is actually present, then run
the existing test suite. No project code, configuration, tests, or documentation were changed
in that first read-only pass except this `PLAN.md`. No commits or pushes were made. The
pre-existing untracked `.omo/` directory and `HANDOVER.md` were left untouched.

Status update after owner approvals (2026-12-24): the first approval covered the two
`ExchangeStateStore.load()` defects described in section 3. A follow-up approval covered the
remaining Phase 0 item: directory fsync after `os.replace` in `trader/exchange/state.py`. All
three approved Phase 0 items are fixed and covered by regression tests; see section 5. No
commits or pushes were made in these later passes.

Status update after owner continuation (2026-12-24): the owner instructed the agent to
continue with next steps. Phases 1, 3 and 4 have since been completed in the working tree; Phase
2 (real TESTNET verification) remains blocked pending explicit owner approval, local testnet
configuration and owner-provided credentials. The working tree changes have not been committed
or pushed.

Initial audit test command (Python 3.12 in a disposable environment):

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR="$RUN_TMP" \
  pytest -q -p no:cacheprovider
```

Initial audit result: **2510 passed in 11.41s, exit code 0**. No failures, errors or skips were
reported. The suite has 94 test files and 1694 declared `test_*` functions before
parametrization. Final Phase 0 result after the directory-fsync change: **2518 passed in 14.18s,
exit code 0** (2514 before that change).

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

### P1 — FIXED: Exchange state writes claimed directory fsync but did not perform it

Initial evidence:

- The module docstring at `trader/exchange/state.py` lines 18-20 said the parent directory
  was fsynced after the atomic rename.
- `_atomic_write_text` flushed/fsynced the temporary file and called `os.replace`, but never
  opened or fsynced the parent directory.
- By contrast, `trader/paper/storage.py` lines 380-455 implement `_sync_directory` and call
  it after replace; tests in `tests/test_paper_storage_validation.py:570-667` verify that
  ordering.
- Existing exchange-state tests did not verify directory fsync behavior.

Impact: on a forced crash or power loss, the rename may not be durable even though the write
claims to be atomic and durable. The previous state file can remain after restart, or the
new file's directory entry can be lost.

Resolution (2026-12-24): `_atomic_write_text` now calls `_sync_directory(path.parent)` from
`trader/paper/storage.py` immediately after `os.replace`, reusing the same platform guard and
unsupported-errno allow-list. A genuine directory-fsync failure propagates to
`ExchangeStateStore.save`, which raises `ExchangeStateError`. Four focused tests in
`tests/test_exchange_execution_safety.py` cover ordering
(file-fsync -> replace -> directory-fsync), unsupported-platform skip, unsupported-errno
tolerance, and real-failure propagation without a leaked temporary file. Full suite after the
change: **2518 passed, exit code 0**.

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
   rate limits, and live timing have not been verified. This is the main gap between
   the passing suite and production confidence. Any future testnet validation requires an owner
   decision and owner-provided testnet credentials; never ask for or commit secrets.
2. **No live-money execution.** This appears intentional. Live trading requires explicit owner
   authorization and is not implemented.
3. **CI test enforcement added; lint/type-check gate not added.** The new
   `.github/workflows/tests.yml` runs the full pytest suite on Python 3.12 for pushes and pull
   requests. No lint or static type-check configuration was added because none is currently
   configured and none was required for this pass.
4. **Strategy evidence is limited, not proof of profitability.** A reproducible live CoinGecko
   validation run for BTC, ETH and SOL is recorded in `artifacts/PHASE3_VALIDATION.md` using
   30-day hourly data, explicit fee/slippage assumptions, and 240/180/180-bar development,
   validation and test periods with 24-bar embargoes. The samples remain short, per-period
   trade counts are small, and BTC/ETH test periods were negative after costs. No parameter
   optimization was performed; the results do not establish a robust live edge.
5. **Network integration is only partly exercised live.** CoinGecko GET requests were exercised
   during the Phase 3 validation, including an observed HTTP 429 rate limit; failure handling
   is covered by focused tests. Binance testnet behavior is still exercised only through
   fakes/unit tests.

## 5. Proposed development plan (subject to owner approval)

Work should proceed in small, verified increments. Keep at most two agents active, with only
one editing the working tree at a time; run an independent review as the second agent when a
change is ready.

### Phase 0 — Fix persistence safety defects (highest priority)

Status (2026-12-24): complete. All three approved Phase 0 defects are fixed and tested. No
commits or pushes were made in the directory-fsync pass.

Completed:

- `ExchangeStateStore.load()` rejects an existing empty or whitespace-only file with
  `ExchangeStateError`; a missing file still returns an empty snapshot.
- An absent `version` is no longer legal: the loader requires an explicit `version` field
  and rejects its absence with `ExchangeStateError`.
- `_atomic_write_text` now fsyncs the parent directory after `os.replace` via
  `_sync_directory(path.parent)` from `trader/paper/storage.py`, preserving the same platform
  and unsupported-errno handling as paper-state writes.
- Focused regression tests in `tests/test_exchange_execution_safety.py` cover a missing file
  (normal first run), empty and whitespace-only files, a missing `version`, and directory
  fsync ordering, unsupported-platform skip, unsupported-errno tolerance, and genuine failure
  propagation with no temporary file left behind.
- Full suite after Phase 0 changes: **2518 passed, exit code 0** (2514 after the load fixes,
  2510 initial audit baseline).

Remaining: none for Phase 0.

Acceptance criteria are met: both documented load failure cases raise rather than yielding an
empty snapshot, exchange state writes fsync the parent directory after replacement with
paper-storage-compatible fallback handling, and all 2518 tests pass.

### Phase 1 — Independent safety and security audit

Status (2026-12-24): complete for the owner-doable audit and fixes. No unresolved high-severity
credential or order-safety finding remains in the reviewed code.

Scope: review credential handling/logging, request signing, path/state validation, fail-closed
behavior of every persisted state file, Telegram authorization/rate-limit boundaries, and
error paths that could cause duplicate or unprotected orders. Produce a findings report with
severity and concrete reproduction evidence. Fix confirmed issues only after review.

Findings fixed with regression tests:

- `trader/exchange/state.py`: persisted `entries_blocked_reason` / `entries_locked_reason`
  and `_string_map()` fields could silently coerce malformed values to absent/blank; they now
  reject non-string, blank and malformed values. `version` now requires an exact integer (a
  boolean or string `"1"` cannot pass as the state version). `_optional_str()` is strict for
  absent (`null`) versus malformed present values.
- `trader/exchange/protection.py`: `ProtectiveOrders.from_record()` now validates notes as a
  list of strings and parses ids, prices and strings strictly instead of coercing malformed
  persisted protection details to `None`/defaults.
- `trader/exchange/binance_futures.py`: malformed successful order/algo responses now map to
  `OrderOutcomeUnknownError` with the client order id rather than leaking raw parsing errors;
  malformed list entries or record payloads now raise `ExchangeTransportError` instead of
  being silently skipped; server time, position mode and ids are strictly validated; base
  URLs with an explicit port or malformed authority are rejected.
- `trader/exchange/binance_futures.py`: `cancel_protective_order()` validates requested ids
  and requires the response to echo the exact requested `algoId` or `clientAlgoId` (an empty
  echoed `clientAlgoId` is accepted only as an absent optional field), rather than accepting
  an unconfirmed success code.

Acceptance criteria are met: no unresolved high-severity credential or order-safety finding
was identified in this pass, every accepted fix has focused regression tests, and the full
suite passed at **2567 passed** (184 focused tests in the three affected test modules;
three additional analyzer/market-history tests were added in Phase 3).

### Phase 2 — Controlled TESTNET verification (owner decision required)

Status: **NEEDS OWNER** — not started. This is the only unfinished phase.

Only after explicit owner approval and with the owner's own local testnet configuration:
verify a minimal entry, protective-order placement, restart reconciliation, close, monitor
cycle, and emergency-stop behavior against the real testnet. Record evidence without
committing credentials or secrets. Until approved, keep this repository in PAPER mode and do
not request keys.

### Phase 3 — Data and strategy validation

Status (2026-12-24): complete.

Acceptance criteria: documented failure modes and validation results, with reproducible
commands and no unsupported performance claims.

- CoinGecko handling reviewed: current-quote and historical requests use a 10-second timeout,
  one attempt, no cache and no automatic retry; failures fail closed rather than substituting
  stale or entry prices. An observed real HTTP 429 during the validation run was recorded as
  public rate limiting and the successful run was spaced to avoid bursts.
- Added focused tests in `tests/test_analyzer.py` and `tests/test_market_history.py` pinning
  rate-limited current quote -> no price without retry, rate-limited analysis -> `WAIT`
  confidence `0` without retry, and historical responses not cached between calls.
- Reproducible validation evidence for BTC/ETH/SOL is in
  `artifacts/PHASE3_VALIDATION.md`: exact command, captured 721-bar windows, fee/slippage
  assumptions, full backtests and chronological out-of-sample results (240/180/180 bars with
  24-bar embargoes). The artifact explicitly notes the short sample, small per-period trade
  counts and negative BTC/ETH test periods, and makes no profitability claim.

### Phase 4 — Operational readiness

Status (2026-12-24): complete.

Acceptance criteria: an operator can verify configuration, run the suite, understand active
blocks, and follow documented recovery steps without editing state files by hand.

- `.github/workflows/tests.yml`: runs the full pytest suite on Python 3.12 for pushes and pull
  requests, with read-only repository permissions and pip caching keyed to both requirements
  files. Workflow YAML was parsed and its steps verified with PyYAML.
- `docs/OPERATIONS.md`: deployment guidance (PAPER default, explicit TESTNET gate, no live
  mode), operator checks through `/settings`, `/status`, `/report` and `/ping`, monitoring and
  health expectations, market-data and exchange failure handling, links to
  `artifacts/EXCHANGE_RECOVERY_RUNBOOK.md`, and a release/rollback checklist.
- `README.md`: links the operations guide, documents the CI workflow, and adds the market-data
  failure/no-retry/no-cache behavior.
- PAPER remains the documented default; TESTNET remains explicit and isolated; live execution
  remains unavailable.

## 6. Approval gate

The owner's continuation instruction authorized the owner-doable Phase 1, Phase 3 and Phase 4
work recorded above. Phase 2 (controlled real TESTNET verification) remains under the explicit
owner approval and credentials gate and was not performed. No commits, pushes, credential
requests, live/testnet orders or state-file edits were performed by the later passes.
