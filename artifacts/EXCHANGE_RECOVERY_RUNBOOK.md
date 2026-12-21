# Exchange Recovery Runbook (Binance Futures testnet)

Operator guide for the safety blocks added by Task F7 (quantity / position
safety) and D-F7-1 / D-F7-2 (adoption conflicts and fail-closed
reconciliation). It documents what the bot already does. It adds no command,
and it deliberately does **not** tell you to edit the bot's state file.

## 1. What the bot does on its own

- One tracked record per exchange position key `(symbol, positionSide)`. In
  one-way mode that key is `(symbol, "BOTH")`, so a LONG and a SHORT share it.
- A fill that would create a second record over an occupied key is refused:
  the submission stays `unknown`, the symbol is blocked with
  `duplicate_position_key`, and no protective orders are placed or cancelled.
- Reconciliation releases a block **only** on positive exchange evidence.
  A missing reply, an empty `openOrders` answer or an unreadable history is
  never enough. That is why some blocks outlive the condition that caused
  them: the bot would rather refuse entries than guess.
- Nothing clears these blocks on a timer, and there is no operator command
  that forces a release.

## 2. Where the state lives

`logs/exchange_state.json` (`DEFAULT_EXCHANGE_STATE_PATH`). It is separate
from `logs/paper_state.json`; paper trading is never affected by the blocks
below.

Read it without changing it:

```bash
python3 - <<'PY'
import json
state = json.load(open("logs/exchange_state.json"))
for key in (
    "entries_blocked_reason",
    "symbol_blocks",
    "submissions",
    "pending_entries",
    "pending_close",
):
    print(key, "=", json.dumps(state.get(key), indent=2, sort_keys=True))
PY
```

Or from the bot itself (read-only): `backend.posture()`,
`backend.symbol_entry_blocks`, `backend.entries_blocked_reason`,
`backend.unresolved_submissions()`.

Do **not** edit, delete or hand-craft this file to unblock trading. A state
file the bot did not write is not evidence, and a hand-removed block reopens
entries while the exchange may still hold the real position.

## 3. Block reasons

| Reason | Scope | Meaning |
| --- | --- | --- |
| `exchange_state_unverified` | account | A position or protection read failed. `positionRisk` is account-wide, so every entry is refused until a reconciliation succeeds. |
| `protection_unconfirmed` | symbol | A protective leg could not be confirmed on the exchange. |
| `protective_order_unresolved` | symbol | A protective leg's outcome is unknown across a restart. |
| `quantity_mismatch` | symbol | Local size and exchange size for the key disagree. |
| `untracked_position` | symbol | The exchange holds a position the bot has no record of. |
| `duplicate_position_key` | symbol | A fill could not be adopted because another tracked record already owns that key. |
| `entry_order_unresolved` | symbol | An entry order was still open and could not be resolved. |

## 4. What releases a block

All of these require a **successful reconciliation** against the exchange
(`startup_reconcile()` at bot start, `reconcile_positions()` afterwards, or
the analysis-path reconcile), with readable `positionRisk`, open orders,
open algo orders and both order histories.

- `exchange_state_unverified`: clears by itself on the next reconciliation
  that reads the account successfully. Retry by restarting the bot or
  letting the next analysis pass reconcile. Never work around it.
- `protection_unconfirmed`, `protective_order_unresolved`: clears when every
  unresolved leg is positively gone — a confirmed cancellation, or a terminal
  status (`CANCELED`, `EXPIRED`, `REJECTED`, ...) in the exchange history —
  and the symbol is flat with no tracked record.
- `quantity_mismatch`, `untracked_position`, `duplicate_position_key`: clear
  only when the exchange shows the symbol flat **or** exactly one tracked
  record matching the exchange size, and the unresolved evidence has terminal
  history.

## 5. `duplicate_position_key` — step by step

1. Stop the bot. Do not place new entries anywhere on the affected symbol.
2. Note the position in the Binance Futures testnet UI: symbol, side, size,
   entry price, and the resting STOP/TP orders.
3. Compare with the bot's records (section 2): `symbol_blocks`, the
   `submissions` entry that is `unknown`, and `pending_entries`.
4. If the exchange holds a position:
   - If it is the tracked position and protected, leave it. The bot will keep
     managing and protecting it; only *new* entries on that symbol are
     refused. Do not cancel its protective orders.
   - If it is genuinely unprotected, close it manually on the exchange. This
     is an exchange action, not a bot-state edit.
5. If the exchange is flat, restart the bot and let `startup_reconcile()` run.
   Read the report and the block state again.
6. If the block is still present, the exchange history does not give terminal
   evidence for the unresolved order. `FILLED` is **not** terminal evidence:
   the order was filled, so it cannot be cancelled (Binance answers `-2011`
   "Unknown order sent."), and the bot refuses to treat the fill as gone.
   This is the fail-closed behaviour, not a stuck retry. Keep the symbol
   blocked, collect the state file plus the exchange order history, and
   escalate for a code-level release. Do not delete the state file and do not
   trade that symbol through this bot until it is released.

## 6. What not to do

- Do not delete `logs/exchange_state.json` to "reset" a block. It discards the
  only record of an unresolved submission.
- Do not cancel protective orders by hand to make a block go away; that is
  how an open position ends up unprotected.
- Do not retry a refused entry repeatedly. Retries are idempotent and will
  keep returning `position_already_open` / `duplicate_position_key`.
- Do not switch to live (real-money) trading to bypass a testnet block.

## 7. Reference

- `trader/exchange/backend.py`: `_adoption_conflict`, `_complete_entry`,
  `startup_reconcile`, `reconcile_positions`, `_neutralise_symbol`,
  `_release_position_blocks`.
- `trader/exchange/protection.py`: `INACTIVE_STATUSES` (does not include
  `FILLED`).
- Regression coverage: `tests/test_exchange_execution_safety.py`
  (`test_f7_*`, `test_f7_d1_*`, `test_f7_d2_*`).
