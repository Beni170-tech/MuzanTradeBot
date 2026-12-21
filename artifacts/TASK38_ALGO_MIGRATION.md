# TASK 38 — Binance Conditional Order API Migration

Read-only-safe report for independent review. No commit, stage or push was
performed. The working tree is the review target: the Task 37 files under
`trader/exchange/` and the Task 36/37 test modules are still untracked, so a
Git diff against HEAD cannot display them (see “Diff access”).

## 1. Scope

Fix F0 from the Task 37 audit: `STOP_MARKET` / `TAKE_PROFIT_MARKET` were being
posted to `POST /fapi/v1/order`, which Binance blocks with
`-4120 STOP_ORDER_SWITCH_ALGO` since the 2025-12-09 Algo Service migration.
The consequence was a rejection of every protective leg, followed by the
existing “unprotected position” flatten, i.e. every entry flattened.

Only conditional-order placement, lookup, cancellation and their recovery
paths changed. Entries, closes, paper trading, Guardian Mode, persistence
schema and the testnet-only refusal are untouched.

## 2. Official API verification

Verified against the official Binance USDⓈ-M Futures documentation:

| Operation | Endpoint | Required / relevant parameters |
|---|---|---|
| Place conditional order | `POST /fapi/v1/algoOrder` | `algoType=CONDITIONAL`, `symbol`, `side`, `type`, `triggerPrice`, `closePosition`, `workingType`, `clientAlgoId`, `newOrderRespType`; `positionSide` in hedge mode |
| Query one | `GET /fapi/v1/algoOrder` | exactly one of `algoId` / `clientAlgoId`; **no `symbol` parameter** |
| Open list | `GET /fapi/v1/openAlgoOrders` | optional `symbol`, `algoType` |
| History | `GET /fapi/v1/allAlgoOrders` | `symbol` required; `limit` default 500, max 1000 |
| Cancel one | `DELETE /fapi/v1/algoOrder` | exactly one of `algoId` / `clientAlgoId`; response `{algoId, clientAlgoId, code:"200", msg:"success"}` |
| Cancel all | `DELETE /fapi/v1/algoOpenOrders` | `symbol` |

Response mapping: `algoId` → `order_id`, `clientAlgoId` → `client_order_id`,
`orderType` → `order_type`, `triggerPrice` → `stop_price`, `algoStatus` →
`status`, `actualQty`/`actualPrice` → executed quantity/price.

Sources:
- https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/New-Algo-Order
- https://developers.binance.com/legacy-docs/derivatives/usds-margined-futures/trade/rest-api/Query-Algo-Order
- https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Query-All-Algo-Orders
- https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Current-All-Algo-Open-Orders
- https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Cancel-Algo-Order
- https://developers.binance.com/docs/derivatives/usds-margined-futures/trade/rest-api/Cancel-All-Algo-Open-Orders
- https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/change-log
  (2025-11-06 entry; effective 2025-12-09; `-4120 STOP_ORDER_SWITCH_ALGO`)

Documented `algoStatus` values used: `NEW` (resting), `CANCELED`, `TRIGGERED`,
`FINISHED`. History retention limits (3 days for CANCELED/EXPIRED with no fill,
90 days overall) are the same as regular order history and are not treated as
proof of death.

## 3. Changed files

### `trader/exchange/models.py`

- `TERMINAL_ORDER_STATUSES` now also contains `TRIGGERED` and `FINISHED`
  (lines 23–37). A triggered conditional order has become a regular order and
  can no longer fire; a finished one is complete. Entry/closing market orders
  never carry these statuses.
- New `ExchangeOrder.from_algo_api` (line 182) maps the Algo Service field
  names onto the existing order shape, including `algoId`/`clientAlgoId` and
  `actualQty`/`actualPrice`. It raises `ValueError` when `algoId` is absent.
- `ProtectiveOrderRequest.to_params` replaced by `to_algo_params` (line 299):
  sends `algoType=CONDITIONAL`, `triggerPrice`, `clientAlgoId`; never sends
  `stopPrice`, `newClientOrderId`, `quantity` or `reduceOnly`.

### `trader/exchange/protection.py`

- `INACTIVE_STATUSES` (line 26) now also contains `TRIGGERED` and `FINISHED`,
  so terminal algo statuses count as “can no longer cover the position”.
  `RESTING_STATUSES` is unchanged (`NEW`, `PARTIALLY_FILLED`).

### `trader/exchange/binance_futures.py`

- `submit_protective_order` posts to `/fapi/v1/algoOrder` with
  `to_algo_params()` and parses the reply with `from_algo_api` (lines 431–500).
  Timeout / transport / `-1006` / `-1007` still raise `OrderOutcomeUnknownError`;
  no retry is added.
- New `get_protective_order` (line 625): `GET /fapi/v1/algoOrder`, exactly one
  of `algo_id` / `client_algo_id`, no symbol.
- New `get_open_protective_orders` (line 660): `GET /fapi/v1/openAlgoOrders`.
- New `get_all_protective_orders` (line 684): `GET /fapi/v1/allAlgoOrders`,
  symbol required.
- New `cancel_protective_order` (line 717): `DELETE /fapi/v1/algoOrder`.
  Accepts only a reply whose `code` is absent, `0`, `"0"`, `200` or `"200"`;
  otherwise raises `ExchangeAPIError`. It synthesises a `CANCELED` order only
  from that documented success acknowledgement. `symbol` is used for the
  returned record and is not sent.
- New `cancel_all_protective_orders` (line 784):
  `DELETE /fapi/v1/algoOpenOrders`.
- The module docstring lists the new endpoints.

### `trader/exchange/backend.py`

- `_PROTECTIVE_ID_PREFIXES` / `_is_protective_client_id` (lines 183–193) decide
  the endpoint namespace from the id this backend minted
  (`MTB-SL-…`, `MTB-TP-…` vs entry/close ids).
- `_safe_reconcile_protective` (line 819): Algo Service lookup by
  `clientAlgoId`; any exchange failure or `-2013` returns `None`, never a
  rejection.
- `_algo_open_orders` / `_open_orders` (lines 1148–1172): the protective
  confirmation list is the algo list; the “is anything resting?” check used for
  neutralisation merges regular and algo lists and fails closed (`None`) if
  either is unavailable.
- `_history_order` (line 1177) reads `allAlgoOrders` for protective ids and
  `allOrders` for entry ids. A missing/unreadable history is still `None`,
  which callers treat as unresolved.
- `reconcile_positions` (lines 1660–1723) confirms protection only from the
  algo open list (`algo_statuses`). Regular order ids can no longer collide
  with algo ids and fake a confirmed leg. If the algo list cannot be read, the
  position is marked `UNCONFIRMED` and its symbol blocked; nothing is
  flattened on that basis.
- `_cancel_protection` (lines 1301–1313) cancels both legs through the algo
  endpoint by `algoId` or `clientAlgoId`.
- `_neutralise_symbol` (lines 1833–1910):
  1. cancels every unresolved id through its own endpoint (algo or regular);
  2. cancels all regular **and** all algo open orders;
  3. requires both open lists to be readable and empty;
  4. requires both histories to be readable and positive terminal evidence for
     every unresolved leg.
  Any failure returns `False`, so the symbol block and unresolved ledger state
  survive.
- `_submit_protective_leg` / `_resolve_attempted_leg` now reconcile an unknown
  or duplicate attempt through the algo lookup + algo history, never by regular
  order lookup.

### Tests

- `tests/test_exchange_execution_safety.py`: fake transport routes conditional
  traffic to `/fapi/v1/algoOrder*`; algo-shaped payloads; assertion updates
  (`triggerPrice`, `clientAlgoId`, `algoId`, `clientAlgoId` cancellation).
  The 13 Task 37 scenarios remain and still pass.
- `tests/test_binance_futures_backend.py`: fake transport updated for
  `algoOrder` placement, `openAlgoOrders`, `algoOpenOrders` and algo cancel.
- `tests/test_binance_algo_orders.py` (new, 20 tests): placement parameters,
  hedge mode, timeout/no retry, lookup by `clientAlgoId` and `algoId`,
  not-found, open/history listings, single and bulk cancellation, cancellation
  refusal, successful backend placement, duplicate `-4116`, restart adoption,
  restart unresolved block, neutralisation only with algo history, failed
  cancellation keeping the block, open-algo-list outage not flattening,
  terminal status mapping, and close cancelling both legs via algo.
- `artifacts/TASK38_NEW_TESTS.patch`: full patch of the new test module.

## 4. Safety invariants

| Invariant | How it is preserved |
|---|---|
| A failed cancellation is never success | A leg is neutralised only by a documented success reply; `-2013` merely skips to history evidence; any other failure returns `False` and keeps the block. |
| A missing lookup is never proof of death | `_safe_reconcile_protective` returns `None`; the algo history is consulted; if neither can prove termination the leg stays `unknown` and the symbol blocked. |
| An unresolved protective order never loses its symbol block | `_neutralise_symbol` needs positive terminal evidence for every unresolved id plus readable, empty regular and algo open lists; otherwise `False`. |
| No flatten on a missing lookup | The flatten path is reachable only from a placement **rejection**, never from reconciliation or a lookup failure. Protected/unprotected decisions from the algo open list only block entries. |
| Restart recovery and idempotency | Client ids were already persisted before the POST and are unchanged (`MTB-SL-…`, `MTB-TP-…`, quantity excluded). They are now sent as `clientAlgoId`; state schema is unchanged, so existing records load. |
| No live trading | Client still rejects any base URL other than the testnet host. |
| Paper trading unchanged | No paper module touched. |

## 5. Test results

Command: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider <paths>`

| Run | Result |
|---|---|
| `test_binance_algo_orders.py`, `test_exchange_execution_safety.py`, `test_binance_futures_client.py`, `test_binance_futures_backend.py`, `test_telegram_testnet_integration.py` | **114 passed** in 1.42 s, exit 0 |
| Full `tests/` | **2347 passed** in 10.04 s, exit 0 |

No failures, errors or skips. One pre-existing warning: pytest-asyncio
`asyncio_default_fixture_loop_scope` is unset.

Environment note: the restored workspace had no `.venv` (checkpoints exclude
dependencies). It was rebuilt from the existing `requirements.txt` and
`requirements-dev.txt`; no requirements file was changed.

## 6. Unresolved risks

1. **No live testnet verification.** No credentials are present, so the real
   algo response bodies, testnet availability of `/fapi/v1/algoOrder`, and live
   `-4116` behaviour were not exercised. The contract was verified against the
   official documentation only.
2. **Task 37 F1 remains out of scope.** After a confirmed close,
   `_cancel_protection` still appends `protective_orders_cancelled` even when a
   cancel raised, and the flat-symbol path can clear a block while an orphan is
   unresolved. The migration makes cancellation target the right endpoint but
   does not change that control flow.
3. **Task 37 F4 stickiness remains.** A cancel that answers `-2011` (not
   `-2013`) maps to a generic error, so neutralisation returns `False` and the
   symbol stays blocked. This is fail-closed, not dangerous, but can require
   operator action.
4. **Algo history retention.** CANCELED/EXPIRED-without-fill older than 3 days
   and anything older than 90 days disappear. An old unresolved leg can never
   gain positive terminal evidence, so the symbol stays blocked indefinitely
   (fail-closed).
5. **Cancel acknowledgement semantics.** `DELETE /fapi/v1/algoOrder` returns a
   code/message, not an `algoStatus`. Treating a documented `code=200` as
   `CANCELED` is the intended contract, but it is an inferred status rather
   than an exchange-reported order state.
6. **Triggered stop handling.** `TRIGGERED`/`FINISHED` are terminal. If such a
   status is discovered while a position is still tracked, the leg is treated
   as gone and the existing flatten path may send a reduce-only close. It
   cannot open or reverse exposure, but it is a behavioural consequence worth
   reviewing.
7. **Placement confirmation timing.** A `NEW` accept response still marks the
   pair `PROTECTED` without an immediate re-query; reconciliation later
   verifies the algo open list. This matches pre-migration behaviour.
8. **No lint configuration** exists in the project, so no lint run was possible.

## 7. Git status

`git status --porcelain` after the task:

```
 M .env.example
 M README.md
 M config/settings.py
 M main.py
 M telegram_bot/handlers.py
 M trader/paper/daily_risk.py
?? artifacts/
?? tests/test_binance_algo_orders.py
?? tests/test_binance_exchange_auth.py
?? tests/test_binance_futures_backend.py
?? tests/test_binance_futures_client.py
?? tests/test_exchange_execution_safety.py
?? tests/test_exchange_mode_selection.py
?? tests/test_telegram_testnet_integration.py
?? trader/exchange/
```

- The six modified tracked files are the pre-existing Task 36 changes,
  untouched by Task 38.
- Nothing is staged (`git diff --cached` is empty).
- Nothing was committed or pushed.
- `artifacts/` and `trader/exchange/` were already untracked before Task 38.

## 8. Diff access

Task 37’s implementation (`trader/exchange/`, six test modules) is untracked, so
Git has no baseline to diff Task 38 against: `git diff` against HEAD only shows
the six Task 36 files, and `git diff --no-index /dev/null <file>` would show a
whole file as newly added. The exact changed functions and line numbers are
listed in section 3; the full new test module is in
`artifacts/TASK38_NEW_TESTS.patch`. Independent review should inspect the
working tree at the listed lines, which is the same review method used for
Task 37.
