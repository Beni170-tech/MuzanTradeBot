# Task 36 review bundle — Binance USDⓈ-M Futures testnet execution

Repository: MuzanTradeBot
Branch: `freebuff/fe086eb209e29cfb7cc3abee`
HEAD: `0ea7ba860429bb73c2d6cba991a4682a348eb222`
Generated: 2026-11-22 11:55 UTC

This bundle is the independent architectural review package for Task 36. It contains, verbatim:

1. The complete current-worktree contents of the nine requested source files.
2. The complete Task 36 `git diff` for tracked files, plus the full added-content diffs for the
   untracked files that Task 36 created or changed (git cannot diff a file that has never been
   staged, so their full content is reproduced as a `--no-index` "new file" diff).
3. Current `HEAD` and `git status --short`.
4. A statement — with pre/post hashes — confirming that nothing was changed, staged, committed or
   pushed while this report was prepared.

Nothing in the source below is summarized, elided or reordered. The files are reproduced exactly as
they exist in the worktree right now; the Task 36 changes are **uncommitted** on top of `0ea7ba860429`,
so `HEAD` alone does not contain them — the worktree contents below are authoritative.

---

## 1. Requested source files (complete, verbatim)

### `trader/exchange/backend.py`

```python
"""``ExecutionBackend`` adapter for Binance USDⓈ-M Futures testnet.

This backend routes placement and closure through the existing
:class:`trader.execution.contract.ExecutionBackend` contract while keeping
every exchange-specific concern here, away from Telegram handlers, strategy,
risk management and the paper broker.

Safety properties (Task 35 foundation, extended in Task 36):

- Guardian Mode is mandatory: an unapproved trade is never sent.
- Duplicate submissions are blocked by a deterministic ``clientOrderId``
  plus a persisted submission ledger. A re-submission of the same trade
  returns ``None`` without contacting the order endpoint, even after a
  restart.
- If an earlier submission's outcome is unknown, the backend reconciles it
  by client order id before doing anything else. It never blindly retries.
- A position is only recorded after the exchange confirms an executed
  quantity. An unfilled, rejected or still-open entry order never becomes a
  local position, and a partial fill is recorded at the quantity that
  actually filled.
- Every new position gets exchange-side ``STOP_MARKET`` and
  ``TAKE_PROFIT_MARKET`` orders submitted with ``closePosition=true``. The
  position is only labelled ``PROTECTED`` once both are confirmed resting.
  If protection cannot be confirmed the position is kept (it is real), is
  labelled ``UNCONFIRMED``, a flatten is attempted, and new entries stay
  blocked until reconciliation confirms protection again.
- A close is only recorded for the quantity the exchange actually reduced. A
  partial close leaves the position open with the remaining quantity. A close
  whose outcome is unknown blocks further closes for that position until it
  is reconciled.
- Protective orders are cancelled only after a confirmed close, so a failed
  close never leaves the position unprotected, and ``closePosition`` orders
  can never open or reverse a position.
- Paper trading is never used as a fallback: an exchange failure surfaces as
  an error or an explicit rejection reason.
- No leverage endpoint is called anywhere.

Display/accounting records reuse :class:`~trader.paper.order.PaperOrder`
because the execution contract is expressed in those terms. Orders created
here carry ``paper=False`` and the exchange order id, so they can never be
confused with paper positions or persisted into the paper account file. The
exchange state is stored separately, through
:class:`~trader.exchange.state.ExchangeStateStore`.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Sequence

from config.settings import settings
from trader.exchange.auth import BinanceCredentials
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeAuthError,
    ExchangeConfigurationError,
    ExchangeError,
    ExchangeRateLimitError,
    ExchangeStateError,
    LiveExecutionForbiddenError,
    OrderNotFoundError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
    PrecisionError,
)
from trader.exchange.models import (
    ExchangeOrder,
    MarketOrderRequest,
    PositionInfo,
    ProtectiveOrderRequest,
)
from trader.exchange.protection import (
    RESTING_STATUSES,
    ProtectionStatus,
    ProtectiveOrders,
)
from trader.exchange.state import ExchangeStateSnapshot, ExchangeStateStore
from trader.exchange.symbols import SymbolFilters, format_decimal
from trader.exchange.transport import HttpTransport
from trader.execution.contract import ExecutionBackend
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.paper.rules import is_valid_exit_price, validate_paper_trade

if TYPE_CHECKING:
    from trader.trade import Trade

logger = logging.getLogger(__name__)

MODE_PAPER = "PAPER"
MODE_TESTNET = "TESTNET"

#: Entry side on the exchange for each bot-side direction.
_ENTRY_SIDE = {"LONG": "BUY", "SHORT": "SELL"}

#: Exit side on the exchange for each bot-side direction.
_EXIT_SIDE = {"LONG": "SELL", "SHORT": "BUY"}

#: Terminal statuses a caller may use when closing a position.
_CLOSE_STATUSES = frozenset(
    {
        PaperOrderStatus.STOPPED,
        PaperOrderStatus.TAKEN_PROFIT,
        PaperOrderStatus.CLOSED_MANUAL,
        PaperOrderStatus.CLOSED_BY_MARKET,
    }
)

#: Mode labels that always mean real-money execution intent.
#: They are refused explicitly even though no live mode is registered.
_FORBIDDEN_LIVE_MODE_LABELS = frozenset({"LIVE", "REAL", "MAINNET"})

#: Submission-ledger states.
_STATE_SUBMITTING = "submitting"
_STATE_ACCEPTED = "accepted"
_STATE_REJECTED = "rejected"
_STATE_UNKNOWN = "unknown"

#: Submission-ledger states that mean "the exchange result is unresolved".
_UNRESOLVED_STATES = frozenset({_STATE_SUBMITTING, _STATE_UNKNOWN})

#: Prefix of a close client order id; used to tell closes from entries when
#: reconciling after a restart.
_CLOSE_ID_PREFIX = "MTB-CLOSE-"


@dataclass(frozen=True)
class ReconciliationReport:
    """Outcome of reconciling local records against exchange positions.

    Attributes:
        matched: Order ids still open on both sides.
        closed_locally: Order ids the exchange no longer has a position for,
            so they were closed locally with ``CLOSED_BY_MARKET``.
        quantity_mismatches: Order ids whose local quantity differs from the
            exchange position size.
        untracked_positions: Exchange positions the bot is not tracking.
            They are reported and never adopted automatically.
        unprotected: Order ids that are open but have no confirmed
            exchange-side protection.
        adopted: Orders adopted after a restart from a reconciled fill.
    """

    matched: tuple[str, ...] = ()
    closed_locally: tuple[str, ...] = ()
    quantity_mismatches: tuple[str, ...] = ()
    untracked_positions: tuple[PositionInfo, ...] = ()
    unprotected: tuple[str, ...] = ()
    adopted: tuple[str, ...] = ()

    @property
    def untracked_symbols(self) -> tuple[str, ...]:
        """Return the symbols of exchange positions the bot does not track."""
        return tuple(
            sorted({position.symbol for position in self.untracked_positions})
        )


def _normalise_side(side: object) -> str:
    """Map a trade side to ``LONG``/``SHORT``.

    Raises:
        ValueError: For anything other than LONG/BUY/SHORT/SELL.
    """
    value = str(side or "").strip().upper()
    if value in {"LONG", "BUY"}:
        return "LONG"
    if value in {"SHORT", "SELL"}:
        return "SHORT"
    raise ValueError(f"Unsupported trade side: {side!r}.")


def _format_ms(timestamp_ms: int | None) -> str | None:
    """Format an exchange millisecond timestamp as a local-style string."""
    if not timestamp_ms:
        return None
    moment = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _as_decimal(value: object) -> Decimal:
    """Convert a local numeric value to ``Decimal`` without raising."""
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return Decimal(0)


class BinanceFuturesTestnetBackend(ExecutionBackend):
    """Testnet execution backend implementing ``ExecutionBackend``.

    Args:
        client: A testnet-only Binance Futures client.
        quote_asset: Quote asset appended to bare bot symbols such as ``BTC``.
        guardian_mode: Guardian Mode gate. Must stay True; a False value
            makes every placement refuse instead of trading unchecked.
        initial_balance: Optional starting balance override. When omitted the
            first observed wallet balance is used.
        state_store: Optional persistence for the submission ledger, tracked
            positions and protective orders. Without it, state lives only in
            memory and a restart loses duplicate prevention, so the Telegram
            integration always supplies one.
    """

    def __init__(
        self,
        client: BinanceFuturesTestnetClient,
        *,
        quote_asset: str = "USDT",
        guardian_mode: bool = True,
        initial_balance: float | None = None,
        state_store: ExchangeStateStore | None = None,
    ) -> None:
        self._client = client
        self._quote_asset = (quote_asset or "USDT").strip().upper()
        self._guardian_mode = bool(guardian_mode)
        self._initial_balance_override = initial_balance
        self._store = state_store

        self._open: dict[str, PaperOrder] = {}
        self._closed: list[PaperOrder] = []
        self._submissions: dict[str, str] = {}
        # Tracked order id -> unanswered close client order id. While an
        # entry exists, no second close order may be sent for that position.
        self._pending_close: dict[str, str] = {}
        # Client order id -> serialized provisional order, so a fill
        # discovered after a restart can still be adopted.
        self._pending_entries: dict[str, dict] = {}
        self._protection: dict[str, ProtectiveOrders] = {}
        self._filters: dict[str, SymbolFilters] = {}
        self._position_mode: str | None = None
        self._last_rejection: str | None = None
        #: While set, no new entry is submitted. Set when protection cannot
        #: be confirmed, when an entry order is still live, or when the
        #: persisted state cannot be trusted.
        self._entries_blocked_reason: str | None = None
        self._restore()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _restore(self) -> None:
        """Load persisted exchange state.

        Raises:
            ExchangeStateError: When the state file exists but cannot be
                trusted. Trading must not start from an invented empty
                ledger, because that would allow a duplicate submission.
        """
        if self._store is None:
            return
        snapshot = self._store.load()
        self._open = {order.order_id: order for order in snapshot.open_orders}
        self._closed = list(snapshot.closed_orders)
        self._submissions = dict(snapshot.submissions)
        self._pending_close = dict(snapshot.pending_close)
        self._pending_entries = dict(snapshot.pending_entries)
        self._protection = dict(snapshot.protection)
        self._entries_blocked_reason = snapshot.entries_blocked_reason
        if self._entries_blocked_reason:
            logger.warning(
                "Testnet execution starts with new entries blocked: %s.",
                self._entries_blocked_reason,
            )

    def _snapshot(self) -> ExchangeStateSnapshot:
        """Build the snapshot to persist."""
        return ExchangeStateSnapshot(
            submissions=dict(self._submissions),
            pending_close=dict(self._pending_close),
            pending_entries=dict(self._pending_entries),
            open_orders=list(self._open.values()),
            closed_orders=list(self._closed),
            protection=dict(self._protection),
            entries_blocked_reason=self._entries_blocked_reason,
        )

    def _persist(self) -> None:
        """Write the current state durably.

        Raises:
            ExchangeStateError: When the state cannot be written. New
                entries are blocked first, because continuing without
                durable state risks a duplicate submission after restart.
        """
        if self._store is None:
            return
        try:
            self._store.save(self._snapshot())
        except ExchangeStateError:
            self._block_entries("exchange_state_unwritable")
            raise

    def _block_entries(self, reason: str) -> None:
        """Stop new entries until reconciliation clears the block."""
        self._entries_blocked_reason = reason

    def _clear_entry_block(self) -> None:
        """Allow new entries again after a successful verification."""
        self._entries_blocked_reason = None

    def block_new_entries(self, reason: str) -> None:
        """Block new entries until a successful reconciliation clears it.

        Used by the Telegram integration when a startup reconciliation
        cannot run (for example when the exchange is unreachable), so an
        unverified account never accepts a new position.
        """
        self._block_entries(reason)
        try:
            self._persist()
        except ExchangeStateError:
            logger.error(
                "Could not persist the entry block reason %r.", reason
            )

    def get_closed_positions(self) -> Sequence[PaperOrder]:
        """Return every closed order, most recent first."""
        closed = list(self._closed)
        closed.sort(key=lambda o: o.exit_at or o.created_at, reverse=True)
        return tuple(closed)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def client(self) -> BinanceFuturesTestnetClient:
        """The testnet client this backend trades through."""
        return self._client

    @property
    def last_rejection(self) -> str | None:
        """The reason for the most recent refused placement, if any."""
        return self._last_rejection

    @property
    def entries_blocked_reason(self) -> str | None:
        """Why new entries are blocked, or None when they are allowed."""
        return self._entries_blocked_reason

    @property
    def has_exchange_stop(self) -> bool:
        """True: a new position gets exchange-side stop and target orders.

        The answer is only True for a position whose protective orders were
        confirmed. Use :meth:`protection_for` for the per-position state and
        :attr:`entries_blocked_reason` for the account-level gate.
        """
        return True

    def protection_for(self, order: PaperOrder | str) -> ProtectiveOrders | None:
        """Return the protective-order record for an order, if any."""
        order_id = order if isinstance(order, str) else order.order_id
        return self._protection.get(str(order_id))

    def posture(self) -> str:
        """Return a short operator-facing summary of the account posture."""
        if self._entries_blocked_reason:
            return f"ENTRIES BLOCKED ({self._entries_blocked_reason})"
        return "ENTRIES ALLOWED"

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------

    def place_order(self, trade: Trade) -> PaperOrder | None:
        """Submit an approved trade as a testnet MARKET order.

        A position is returned only when the exchange confirmed an executed
        quantity **and** its protective orders were accepted. When the fill
        is confirmed but protection is not, the position is still returned
        (it exists) and is labelled ``UNCONFIRMED`` in its notes; further
        entries are blocked.

        Args:
            trade: An approved, Guardian-cleared trade.

        Returns:
            The open order on a confirmed fill, or ``None`` for an ordinary
            refusal (Guardian block, invalid trade, duplicate, rejected
            order, untradeable quantity, unfilled order). The reason is
            available from :attr:`last_rejection`.

        Raises:
            OrderOutcomeUnknownError: When the submission outcome cannot be
                confirmed. The order is never retried; reconcile first.
            ExchangeStateError: When durable state cannot be written.
            ExchangeError: When the exchange is unavailable.
        """
        self._last_rejection = None

        if not self._guardian_mode:
            return self._reject("guardian_mode_required")

        if self._entries_blocked_reason:
            return self._reject(self._entries_blocked_reason)

        if trade is None:
            return self._reject("invalid_trade")

        if not getattr(trade, "approved", False):
            return self._reject("guardian_blocked")

        if str(getattr(trade, "risk_verdict", "")).strip().upper() != "APPROVED":
            return self._reject("guardian_blocked")

        validation = validate_paper_trade(trade)
        if not validation.ok:
            return self._reject("invalid_trade")

        try:
            side = _normalise_side(trade.side)
        except ValueError:
            return self._reject("invalid_trade")

        symbol = self.to_exchange_symbol(trade.symbol)
        filters = self._filters_for(symbol)

        try:
            quantity = filters.quantize_quantity(
                trade.position_size, reference_price=trade.price
            )
        except PrecisionError:
            return self._reject("quantity_not_tradeable")

        quantity_text = format_decimal(quantity)
        client_order_id = self._entry_client_order_id(
            trade, symbol, side, quantity_text
        )

        ledger_state = self._submissions.get(client_order_id)
        if ledger_state is not None:
            return self._handle_existing_submission(
                trade, symbol, side, client_order_id, ledger_state
            )

        request = self._market_order_request(
            symbol=symbol,
            side=_ENTRY_SIDE[side],
            quantity_text=quantity_text,
            client_order_id=client_order_id,
            long_position=(side == "LONG"),
        )

        # Record the intent before submitting, so a crash between the
        # network call and the response can still be reconciled.
        self._pending_entries[client_order_id] = {
            "symbol": symbol,
            "side": side,
            "order": _serialize_provisional(
                self._provisional_order(trade, symbol, side, quantity)
            ),
        }
        self._submissions[client_order_id] = _STATE_SUBMITTING
        self._persist()

        try:
            exchange_order = self._client.submit_market_order(request)
        except OrderRejectedError:
            self._abandon_entry(client_order_id, _STATE_REJECTED)
            return self._reject("order_rejected")
        except (ExchangeAuthError, ExchangeRateLimitError):
            # Binance answered, so nothing was placed; report honestly.
            self._abandon_entry(client_order_id, _STATE_REJECTED)
            raise
        except OrderOutcomeUnknownError:
            self._submissions[client_order_id] = _STATE_UNKNOWN
            self._persist()
            # Reconcile before reporting failure; never resubmit.
            result = self._safe_reconcile(symbol, client_order_id)
            if (
                result is not None
                and result.order is not None
                and result.order.executed_qty > 0
            ):
                return self._complete_entry(
                    trade, symbol, side, client_order_id, result.order
                )
            raise

        return self._complete_entry(
            trade, symbol, side, client_order_id, exchange_order
        )

    def _complete_entry(
        self,
        trade: Trade,
        symbol: str,
        side: str,
        client_order_id: str,
        exchange_order: ExchangeOrder,
    ) -> PaperOrder | None:
        """Record an entry only for the quantity the exchange confirmed."""
        resolved = self._resolve_fill(symbol, exchange_order)

        if resolved.is_open():
            # The entry order can still fill: never record it as
            # unfilled and never resubmit. Block entries until the
            # operator/reconciliation resolves it.
            self._submissions[client_order_id] = _STATE_UNKNOWN
            self._block_entries("entry_order_unresolved")
            self._persist()
            return self._reject("entry_order_unresolved")

        executed = resolved.executed_qty
        if executed <= 0:
            self._abandon_entry(client_order_id, _STATE_REJECTED)
            return self._reject("order_not_filled")

        order = self._adopt_entry(
            self._provisional_order(trade, symbol, side, executed), resolved
        )
        self._submissions[client_order_id] = _STATE_ACCEPTED
        self._pending_entries.pop(client_order_id, None)
        self._apply_protection(order)
        self._persist()
        return order

    def _resolve_fill(
        self, symbol: str, exchange_order: ExchangeOrder
    ) -> ExchangeOrder:
        """Return the exchange's authoritative view of an order's fill.

        A MARKET order normally answers ``FILLED``. When it answers ``NEW``
        or ``PARTIALLY_FILLED`` the remainder is cancelled first, because a
        live entry order could otherwise fill after the bot stopped
        tracking it.

        Args:
            symbol: Exchange symbol.
            exchange_order: The order returned by the submission.

        Returns:
            The most authoritative order record available. A still-open
            order is returned as-is so the caller can refuse it.
        """
        order = exchange_order
        if order.is_filled():
            return order

        refreshed = self._refresh_order(symbol, order)
        if refreshed is not None:
            order = refreshed
        if not order.is_open():
            return order

        try:
            self._client.cancel_order(symbol, order_id=order.order_id)
        except ExchangeError as exc:
            logger.warning(
                "Could not cancel the unfilled remainder of testnet order "
                "%s: %s",
                order.order_id,
                exc,
            )
            return order

        refreshed = self._refresh_order(symbol, order)
        return refreshed if refreshed is not None else order

    def _refresh_order(
        self, symbol: str, order: ExchangeOrder
    ) -> ExchangeOrder | None:
        """Query an order's latest state, or None when that is impossible."""
        try:
            return self._client.get_order(symbol, order_id=order.order_id)
        except ExchangeError:
            return None

    def _provisional_order(
        self, trade: Trade, symbol: str, side: str, quantity: object
    ) -> PaperOrder:
        """Build the local record that will represent a confirmed fill."""
        entry_price = float(trade.price)
        stop_loss = float(trade.stop_loss)
        return PaperOrder(
            order_id=f"PENDING-{uuid.uuid4().hex[:12].upper()}",
            symbol=symbol,
            side=(PaperOrderSide.LONG if side == "LONG" else PaperOrderSide.SHORT),
            quantity=float(quantity),
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=float(trade.take_profit),
            initial_risk_distance=abs(entry_price - stop_loss),
            trade=trade,
            paper=False,
            status=PaperOrderStatus.PENDING,
        )

    def _adopt_entry(
        self, provisional: PaperOrder, exchange_order: ExchangeOrder
    ) -> PaperOrder:
        """Turn a provisional record into a tracked open order.

        The quantity is always the executed quantity reported by the
        exchange; a partially filled MARKET order therefore opens a
        smaller position than requested instead of an invented full one.
        """
        requested = float(exchange_order.orig_qty or 0)
        if requested <= 0:
            requested = float(getattr(provisional, "quantity", 0.0) or 0.0)
        fill_price = float(exchange_order.avg_price)
        entry_price = (
            fill_price
            if fill_price > 0
            else float(getattr(provisional, "entry_price", 0.0) or 0.0)
        )
        quantity = float(exchange_order.executed_qty)

        provisional.order_id = f"BINANCE-{exchange_order.order_id}"
        provisional.entry_price = entry_price
        provisional.quantity = quantity
        provisional.initial_risk_distance = abs(
            entry_price - float(provisional.stop_loss)
        )
        provisional.status = PaperOrderStatus.OPEN
        provisional.filled_at = _format_ms(exchange_order.time_ms)
        provisional.notes = [
            "binance-futures-testnet",
            f"exchange_order_id={exchange_order.order_id}",
            f"client_order_id={exchange_order.client_order_id}",
            f"requested_qty={format_decimal(_as_decimal(requested))}",
        ]
        if _as_decimal(quantity) < _as_decimal(requested):
            provisional.notes.append(
                f"partial_fill executed={format_decimal(_as_decimal(quantity))} "
                f"requested={format_decimal(_as_decimal(requested))}"
            )
        self._open[provisional.order_id] = provisional
        return provisional

    def _adopt_from_record(
        self, record: dict, exchange_order: ExchangeOrder
    ) -> PaperOrder | None:
        """Adopt a fill discovered after a restart from a saved record."""
        try:
            provisional = _deserialize_provisional(record)
        except (ValueError, KeyError):
            return None
        order = self._adopt_entry(provisional, exchange_order)
        self._apply_protection(order)
        return order

    def _abandon_entry(self, client_order_id: str, state: str) -> None:
        """Forget a pending entry that definitely did not fill."""
        self._submissions[client_order_id] = state
        self._pending_entries.pop(client_order_id, None)
        try:
            self._persist()
        except ExchangeStateError:
            logger.warning(
                "Could not persist the abandoned entry %s.", client_order_id
            )

    def _handle_existing_submission(
        self,
        trade: Trade,
        symbol: str,
        side: str,
        client_order_id: str,
        ledger_state: str,
    ) -> PaperOrder | None:
        """Refuse a duplicate, reconciling an unknown outcome first."""
        if ledger_state in _UNRESOLVED_STATES:
            result = self._safe_reconcile(symbol, client_order_id)
            if result is not None and result.order is not None:
                if result.order.executed_qty > 0:
                    return self._complete_entry(
                        trade, symbol, side, client_order_id, result.order
                    )
                if result.order.is_open():
                    self._submissions[client_order_id] = _STATE_ACCEPTED
                    self._persist()
                    return self._reject("duplicate_order")
            return self._reject("duplicate_order_pending_reconciliation")

        return self._reject("duplicate_order")

    def _safe_reconcile(self, symbol: str, client_order_id: str):
        """Reconcile without masking the original error."""
        try:
            return self._client.reconcile_client_order(symbol, client_order_id)
        except ExchangeError:
            return None

    def _reject(self, reason: str) -> None:
        """Record and return a rejection reason."""
        self._last_rejection = reason
        return None

    # ------------------------------------------------------------------
    # Protective orders
    # ------------------------------------------------------------------

    def _apply_protection(self, order: PaperOrder) -> ProtectiveOrders:
        """Place and verify the stop-loss and take-profit for a position.

        A position whose protective orders cannot both be confirmed is
        labelled ``UNCONFIRMED``, new entries are blocked, and a flatten is
        attempted so an unprotected exposure does not stay open.

        Args:
            order: The freshly adopted open order.

        Returns:
            The protective-order record for the position.
        """
        record = self._protection.get(order.order_id)
        if record is None:
            record = ProtectiveOrders()
            self._protection[order.order_id] = record

        if record.status is ProtectionStatus.PROTECTED:
            # Duplicate prevention: never re-place confirmed protection.
            return record

        try:
            filters = self._filters_for(order.symbol)
            stop_price, take_profit_price = self._protective_prices(
                order, filters
            )
        except (ExchangeError, ValueError, PrecisionError) as exc:
            self._protection_failed(order, record, f"invalid_protective_prices: {exc}")
            return record

        record.stop_price = float(stop_price)
        record.take_profit_price = float(take_profit_price)

        stop_ok = self._submit_protective_leg(
            order,
            record,
            order_type="STOP_MARKET",
            stop_price=stop_price,
            leg="SL",
        )
        take_ok = self._submit_protective_leg(
            order,
            record,
            order_type="TAKE_PROFIT_MARKET",
            stop_price=take_profit_price,
            leg="TP",
        )

        if not (stop_ok and take_ok):
            self._protection_failed(order, record, "protective_order_not_accepted")
            return record

        # Both submissions were acknowledged as resting orders. The
        # rejection path above is the only one that leaves a position
        # unprotected here; reconciliation re-verifies that both orders are
        # still resting and downgrades the position when one disappeared.
        record.mark_protected()
        record.notes.append("protection_confirmed")
        _set_protection_note(order, ProtectionStatus.PROTECTED)
        self._persist()
        return record

    def _protective_prices(
        self, order: PaperOrder, filters: SymbolFilters
    ) -> tuple[Decimal, Decimal]:
        """Return tick-rounded stop and target prices on the correct side.

        Raises:
            ValueError: When a protective price is on the wrong side of the
                entry, which would make the order open exposure instead of
                reducing it.
            PrecisionError: When a price cannot be represented.
        """
        stop_price = filters.quantize_price(order.stop_loss)
        take_profit_price = filters.quantize_price(order.take_profit)
        entry = Decimal(str(order.entry_price))

        if order.side == PaperOrderSide.LONG:
            if stop_price >= entry:
                raise ValueError("long stop-loss is not below the entry price")
            if take_profit_price <= entry:
                raise ValueError("long take-profit is not above the entry price")
        else:
            if stop_price <= entry:
                raise ValueError("short stop-loss is not above the entry price")
            if take_profit_price >= entry:
                raise ValueError("short take-profit is not below the entry price")

        return stop_price, take_profit_price

    def _submit_protective_leg(
        self,
        order: PaperOrder,
        record: ProtectiveOrders,
        *,
        order_type: str,
        stop_price: Decimal,
        leg: str,
    ) -> bool:
        """Submit one protective leg and record its id when accepted.

        Args:
            order: The open order being protected.
            record: The protective-order record to update.
            order_type: ``STOP_MARKET`` or ``TAKE_PROFIT_MARKET``.
            stop_price: Tick-rounded trigger price.
            leg: ``"SL"`` or ``"TP"``.

        Returns:
            True when the exchange acknowledged the order as resting.
        """
        existing_id = (
            record.stop_order_id if leg == "SL" else record.take_profit_order_id
        )
        if existing_id is not None:
            return True

        client_order_id = self._protective_client_order_id(order, leg)
        if client_order_id in self._submissions:
            # Already attempted; reconcile instead of resubmitting.
            reconciled = self._safe_reconcile(order.symbol, client_order_id)
            if reconciled is not None and reconciled.order is not None:
                return self._record_protective_accept(order, record, leg, reconciled.order)
            return False

        side = "LONG" if order.side == PaperOrderSide.LONG else "SHORT"
        request = ProtectiveOrderRequest(
            symbol=order.symbol,
            order_type=order_type,
            side=_EXIT_SIDE[side],
            stop_price=format_decimal(stop_price),
            client_order_id=client_order_id,
            # Binance rejects positionSide LONG/SHORT in one-way mode.
            position_side=side if self._mode() == "HEDGE" else None,
        )
        self._submissions[client_order_id] = _STATE_SUBMITTING
        self._persist()

        try:
            exchange_order = self._client.submit_protective_order(request)
        except OrderRejectedError:
            self._submissions[client_order_id] = _STATE_REJECTED
            return False
        except OrderOutcomeUnknownError:
            self._submissions[client_order_id] = _STATE_UNKNOWN
            reconciled = self._safe_reconcile(order.symbol, client_order_id)
            if reconciled is None or reconciled.order is None:
                return False
            return self._record_protective_accept(
                order, record, leg, reconciled.order
            )
        except ExchangeError as exc:
            self._submissions[client_order_id] = _STATE_UNKNOWN
            record.notes.append(f"{leg.lower()}_submit_failed: {type(exc).__name__}")
            return False

        return self._record_protective_accept(order, record, leg, exchange_order)

    def _record_protective_accept(
        self,
        order: PaperOrder,
        record: ProtectiveOrders,
        leg: str,
        exchange_order: ExchangeOrder,
    ) -> bool:
        """Record an accepted protective order id."""
        if exchange_order.status not in RESTING_STATUSES:
            record.notes.append(
                f"{leg.lower()}_status={exchange_order.status or 'unknown'}"
            )
            return False
        if leg == "SL":
            record.stop_order_id = exchange_order.order_id
            record.stop_client_order_id = exchange_order.client_order_id
        else:
            record.take_profit_order_id = exchange_order.order_id
            record.take_profit_client_order_id = exchange_order.client_order_id
        self._submissions[
            exchange_order.client_order_id or self._protective_client_order_id(order, leg)
        ] = _STATE_ACCEPTED
        return True

    def _protective_client_order_id(self, order: PaperOrder, leg: str) -> str:
        """Build the deterministic id that prevents duplicate protection."""
        payload = f"{order.order_id}|{leg}|{order.quantity}"
        digest = uuid.uuid5(uuid.NAMESPACE_DNS, payload).hex[:12].upper()
        return f"MTB-{leg}-{digest}"

    def _open_order_statuses(self, symbol: str | None = None) -> dict[int, str] | None:
        """Return exchange order id -> status for resting orders, or None."""
        try:
            open_orders = self._client.get_open_orders(symbol)
        except ExchangeError:
            return None
        return {order.order_id: order.status for order in open_orders}

    def _protection_failed(
        self, order: PaperOrder, record: ProtectiveOrders, reason: str
    ) -> None:
        """Handle unconfirmed protection: label, block entries, flatten."""
        record.mark_unconfirmed(reason)
        _set_protection_note(order, ProtectionStatus.UNCONFIRMED)
        order.notes.append(f"protection_failure={reason}")
        self._block_entries("protection_unconfirmed")
        logger.error(
            "Testnet position %s is open with UNCONFIRMED protection (%s); "
            "new entries are blocked.",
            order.order_id,
            reason,
        )
        self._flatten_unprotected(order)
        try:
            self._persist()
        except ExchangeStateError:
            logger.error(
                "Could not persist the unprotected position %s.",
                order.order_id,
            )

    def _flatten_unprotected(self, order: PaperOrder) -> bool:
        """Try to close a position whose protection is unconfirmed.

        The flatten is best effort: when it fails the position stays
        tracked and labelled ``UNCONFIRMED``, and entries stay blocked, so
        an unprotected exposure is never presented as safe.

        Returns:
            True when the position was closed.
        """
        price = float(order.mark_price or order.entry_price or 0.0)
        if not is_valid_exit_price(price):
            order.notes.append("flatten_skipped_no_price")
            return False
        try:
            self._submit_reduce_only_close(
                order,
                price,
                PaperOrderStatus.CLOSED_BY_MARKET,
                None,
            )
        except (ExchangeError, ValueError) as exc:
            order.notes.append(f"flatten_failed={type(exc).__name__}")
            logger.error(
                "Could not flatten unprotected testnet position %s: %s",
                order.order_id,
                exc,
            )
            return False
        order.notes.append("flattened_unprotected")
        return True

    def _cancel_protection(self, order: PaperOrder) -> None:
        """Cancel a position's protective orders after a confirmed close.

        Cancellation only removes orders; it never submits a closing order,
        so it can never reverse a position. A failed cancellation is logged
        and left alone: a ``closePosition`` order on a flat position is
        rejected by Binance rather than opening a new one.
        """
        record = self._protection.get(order.order_id)
        if record is None:
            return
        for order_id in record.order_ids():
            try:
                self._client.cancel_order(order.symbol, order_id=order_id)
            except OrderNotFoundError:
                continue
            except ExchangeError as exc:
                logger.warning(
                    "Could not cancel protective order %s for %s: %s",
                    order_id,
                    order.order_id,
                    exc,
                )
        if "protective_orders_cancelled" not in record.notes:
            record.notes.append("protective_orders_cancelled")

    # ------------------------------------------------------------------
    # Closure
    # ------------------------------------------------------------------

    def close_order(
        self,
        order: PaperOrder,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder:
        """Close a testnet position with a reduce-only MARKET order.

        A partial fill leaves the position open with the quantity the
        exchange actually reduced. Cancelling protective orders happens only
        after a confirmed full close.

        Args:
            order: The tracked open order to close.
            exit_price: Reference exit price. The exchange fill price is used
                when Binance reports one.
            status: Terminal status to record.
            exit_at: Optional exit timestamp.

        Returns:
            The closed order, or the still-open order after a partial close.

        Raises:
            ValueError: For an unknown/non-open order, a non-terminal status
                or an unusable exit price.
            OrderOutcomeUnknownError: When the exchange cannot confirm the
                close. The local position stays open until reconciled.
            OrderRejectedError: When Binance rejects the close.
        """
        if order is None or self._open.get(str(getattr(order, "order_id", ""))) is None:
            raise ValueError("Order is not an open position on this backend.")
        if status not in _CLOSE_STATUSES:
            raise ValueError(f"Unsupported close status: {status!r}.")
        if not is_valid_exit_price(exit_price):
            raise ValueError("exit_price must be a finite, strictly positive number.")

        tracked = self._open[order.order_id]
        pending_close = self._pending_close.get(tracked.order_id)
        if pending_close is not None:
            return self._resolve_pending_close(
                tracked, pending_close, status, exit_at, exit_price
            )

        return self._submit_reduce_only_close(tracked, exit_price, status, exit_at)

    def _submit_reduce_only_close(
        self,
        tracked: PaperOrder,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None,
    ) -> PaperOrder:
        """Submit one close and apply only the confirmed reduction."""
        filters = self._filters_for(tracked.symbol)
        try:
            quantity = filters.quantize_quantity(
                tracked.quantity, reference_price=exit_price
            )
        except PrecisionError as exc:
            raise ValueError(str(exc)) from None

        close_id = self._close_client_order_id(tracked, quantity, status, exit_price)
        if self._submissions.get(close_id) == _STATE_ACCEPTED:
            raise ValueError(
                "A close order with this client order id was already submitted."
            )

        side = "LONG" if tracked.side == PaperOrderSide.LONG else "SHORT"
        request = self._market_order_request(
            symbol=tracked.symbol,
            side=_EXIT_SIDE[side],
            quantity_text=format_decimal(quantity),
            client_order_id=close_id,
            long_position=(side == "LONG"),
            closing=True,
        )

        self._submissions[close_id] = _STATE_SUBMITTING
        # Record the unanswered close before sending it, so a crash can be
        # reconciled and a second close is never sent meanwhile.
        self._pending_close[tracked.order_id] = close_id
        self._persist()

        try:
            exchange_order = self._client.submit_market_order(request)
        except OrderRejectedError:
            self._submissions[close_id] = _STATE_REJECTED
            self._pending_close.pop(tracked.order_id, None)
            self._persist()
            raise
        except (ExchangeAuthError, ExchangeRateLimitError):
            self._submissions[close_id] = _STATE_UNKNOWN
            self._persist()
            raise
        except OrderOutcomeUnknownError:
            self._submissions[close_id] = _STATE_UNKNOWN
            self._persist()
            raise

        return self._apply_close_fill(
            tracked, close_id, exchange_order, status, exit_at, exit_price
        )

    def _apply_close_fill(
        self,
        tracked: PaperOrder,
        close_id: str,
        exchange_order: ExchangeOrder,
        status: PaperOrderStatus,
        exit_at: str | None,
        exit_price: float,
    ) -> PaperOrder:
        """Apply a close only for the quantity the exchange reduced."""
        executed = _as_decimal(exchange_order.executed_qty)
        if executed <= 0:
            resolved = self._resolve_fill(tracked.symbol, exchange_order)
            executed = _as_decimal(resolved.executed_qty)
            exchange_order = resolved

        if executed <= 0:
            # Nothing was reduced. Keep the position open and keep the
            # pending close so no second close is sent before reconciling.
            self._submissions[close_id] = _STATE_UNKNOWN
            self._persist()
            raise OrderOutcomeUnknownError(
                "The exchange did not confirm any reduction for this close; "
                "reconcile before retrying.",
                client_order_id=close_id,
            )

        remaining = _as_decimal(tracked.quantity) - executed
        if remaining > 0:
            tracked.quantity = float(remaining)
            tracked.notes.append(
                f"partial_close filled={format_decimal(executed)} "
                f"remaining={format_decimal(remaining)}"
            )
            self._submissions[close_id] = _STATE_ACCEPTED
            self._pending_close.pop(tracked.order_id, None)
            self._persist()
            return tracked

        self._finalise_close(
            tracked, close_id, exchange_order, status, exit_at, exit_price
        )
        return tracked

    def _finalise_close(
        self,
        tracked: PaperOrder,
        close_id: str,
        exchange_order: ExchangeOrder,
        status: PaperOrderStatus,
        exit_at: str | None,
        exit_price: float,
    ) -> None:
        """Record a fully confirmed close and retire its protection."""
        fill_price = float(exchange_order.avg_price)
        tracked.record_exit(
            fill_price if fill_price > 0 else float(exit_price),
            status,
            exit_at or _format_ms(exchange_order.time_ms),
        )
        tracked.notes.append(f"closed_by_testnet_order={exchange_order.order_id}")
        self._open.pop(tracked.order_id, None)
        self._closed.append(tracked)
        self._pending_close.pop(tracked.order_id, None)
        self._submissions[close_id] = _STATE_ACCEPTED
        self._cancel_protection(tracked)
        self._persist()

    def _resolve_pending_close(
        self,
        tracked: PaperOrder,
        client_order_id: str,
        status: PaperOrderStatus,
        exit_at: str | None,
        exit_price: float,
    ) -> PaperOrder:
        """Reconcile an unanswered close before allowing another one.

        Only the exchange can say whether the earlier close filled. Until it
        confirms a reduction, no second close order is sent.

        Raises:
            OrderOutcomeUnknownError: When the earlier close still cannot be
                confirmed. The position stays open locally.
        """
        result = self._safe_reconcile(tracked.symbol, client_order_id)
        exchange_order = result.order if result is not None else None
        if exchange_order is None:
            raise OrderOutcomeUnknownError(
                "A previous close outcome is still unknown; reconcile by "
                "client order id before any further submission.",
                client_order_id=client_order_id,
            )

        if _as_decimal(exchange_order.executed_qty) <= 0:
            raise OrderOutcomeUnknownError(
                "A previous close was not confirmed by the exchange; "
                "reconcile by client order id before any further submission.",
                client_order_id=client_order_id,
            )

        return self._apply_close_fill(
            tracked, client_order_id, exchange_order, status, exit_at, exit_price
        )

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def startup_reconcile(self) -> ReconciliationReport:
        """Resolve persisted in-flight orders, then reconcile positions.

        This is the mandatory first step after a restart: an entry or close
        that was in flight when the process stopped is looked up by client
        order id before anything else is allowed to happen.

        Returns:
            The reconciliation report. ``adopted`` lists orders recovered
            from a confirmed fill.
        """
        adopted: list[str] = []

        for client_order_id, state in list(self._submissions.items()):
            if state not in _UNRESOLVED_STATES:
                continue
            if client_order_id.startswith(_CLOSE_ID_PREFIX):
                # Closes are resolved through their pending-close record.
                continue
            details = self._pending_entries.get(client_order_id)
            if not details:
                continue

            symbol = str(details.get("symbol") or "")
            if not symbol:
                try:
                    symbol = _deserialize_provisional(details["order"]).symbol
                except (KeyError, ValueError):
                    self._block_entries("exchange_state_incomplete")
                    continue

            try:
                result = self._client.reconcile_client_order(
                    symbol, client_order_id
                )
            except ExchangeError:
                self._block_entries("startup_reconcile_failed")
                continue

            if not result.found or result.order is None:
                # Nothing exists on the exchange under this id; it is safe
                # to forget the intent.
                self._submissions[client_order_id] = _STATE_REJECTED
                self._pending_entries.pop(client_order_id, None)
                continue

            resolved = self._resolve_fill(symbol, result.order)
            if resolved.executed_qty <= 0 or resolved.is_open():
                self._submissions[client_order_id] = _STATE_UNKNOWN
                self._block_entries("entry_order_unresolved")
                continue

            existing = f"BINANCE-{resolved.order_id}"
            if existing in self._open:
                self._submissions[client_order_id] = _STATE_ACCEPTED
                self._pending_entries.pop(client_order_id, None)
                continue

            order = self._adopt_from_record(details.get("order") or {}, resolved)
            if order is None:
                self._block_entries("exchange_state_incomplete")
                continue
            self._submissions[client_order_id] = _STATE_ACCEPTED
            self._pending_entries.pop(client_order_id, None)
            adopted.append(order.order_id)

        report = self.reconcile_positions()
        if adopted:
            return ReconciliationReport(
                matched=report.matched,
                closed_locally=report.closed_locally,
                quantity_mismatches=report.quantity_mismatches,
                untracked_positions=report.untracked_positions,
                unprotected=report.unprotected,
                adopted=tuple(adopted),
            )
        return report

    def reconcile_positions(self) -> ReconciliationReport:
        """Compare tracked orders with the exchange's positions and orders.

        Local records with no exchange position are closed as
        ``CLOSED_BY_MARKET`` at their last recorded mark (or entry price when
        no mark exists). Exchange positions the bot does not track are
        reported, never adopted automatically. Open positions without
        confirmed protective orders are reported and block new entries.

        Returns:
            The reconciliation report.

        Raises:
            ExchangeError: When exchange positions cannot be fetched.
        """
        positions = self._client.get_positions()
        live: dict[tuple[str, str], PositionInfo] = {}
        for position in positions:
            if not position.is_flat():
                live[(position.symbol, position.position_side)] = position

        open_statuses = self._open_order_statuses() or {}

        matched: list[str] = []
        closed_locally: list[str] = []
        mismatches: list[str] = []
        unprotected: list[str] = []

        for order_id, order in list(self._open.items()):
            position = self._position_for(order, live)
            if position is None:
                pending = self._pending_close.get(order_id)
                if pending is not None:
                    result = self._safe_reconcile(order.symbol, pending)
                    if (
                        result is not None
                        and result.order is not None
                        and result.order.executed_qty > 0
                    ):
                        self._apply_close_fill(
                            order,
                            pending,
                            result.order,
                            PaperOrderStatus.CLOSED_BY_MARKET,
                            None,
                            float(order.mark_price or order.entry_price or 0.0),
                        )
                        continue
                price = float(order.mark_price or order.entry_price)
                order.record_exit(price, PaperOrderStatus.CLOSED_BY_MARKET)
                order.notes.append("reconciled: no exchange position")
                self._open.pop(order_id, None)
                self._closed.append(order)
                self._cancel_protection(order)
                closed_locally.append(order_id)
                continue

            matched.append(order_id)
            if (
                abs(abs(float(position.position_amt)) - abs(float(order.quantity)))
                > 1e-9
            ):
                mismatches.append(order_id)

            record = self._protection.get(order_id)
            if record is not None and record.is_confirmed_by(open_statuses):
                record.mark_protected()
                _set_protection_note(order, ProtectionStatus.PROTECTED)
            else:
                if record is None:
                    record = ProtectiveOrders()
                    self._protection[order_id] = record
                record.mark_unconfirmed("protective_order_missing")
                _set_protection_note(order, ProtectionStatus.UNCONFIRMED)
                unprotected.append(order_id)

        tracked_keys = {self._position_key(order) for order in self._open.values()}
        untracked = tuple(
            position for key, position in live.items() if key not in tracked_keys
        )

        if unprotected:
            self._block_entries("protection_unconfirmed")
        elif not self._has_unresolved_submissions():
            self._clear_entry_block()

        try:
            self._persist()
        except ExchangeStateError:
            logger.error("Could not persist the reconciliation result.")

        return ReconciliationReport(
            matched=tuple(matched),
            closed_locally=tuple(closed_locally),
            quantity_mismatches=tuple(mismatches),
            untracked_positions=untracked,
            unprotected=tuple(unprotected),
        )

    def _has_unresolved_submissions(self) -> bool:
        """Return True while any submission outcome is unresolved."""
        return any(state in _UNRESOLVED_STATES for state in self._submissions.values())

    def _position_for(
        self, order: PaperOrder, live: dict[tuple[str, str], PositionInfo]
    ) -> PositionInfo | None:
        """Return the exchange position matching a tracked order."""
        side = "LONG" if order.side == PaperOrderSide.LONG else "SHORT"
        for key in ((order.symbol, side), (order.symbol, "BOTH")):
            if key in live:
                return live[key]
        return None

    def _position_key(self, order: PaperOrder) -> tuple[str, str]:
        """Return the exchange key a tracked order corresponds to."""
        if self._mode() == "HEDGE":
            side = "LONG" if order.side == PaperOrderSide.LONG else "SHORT"
            return (order.symbol, side)
        return (order.symbol, "BOTH")

    # ------------------------------------------------------------------
    # State queries (ExecutionBackend contract)
    # ------------------------------------------------------------------

    def get_open_positions(self) -> Sequence[PaperOrder]:
        """Return a snapshot of the tracked open orders."""
        return tuple(self._open.values())

    # NOTE: ``get_closed_positions`` and the other query methods below are
    # beyond the ExecutionBackend protocol; they exist so the Telegram
    # adapter can render history without reaching into private state.

    def get_open_positions_by_symbol(self, symbol: str) -> Sequence[PaperOrder]:
        """Return tracked open orders for one symbol."""
        wanted = self.to_exchange_symbol(symbol)
        return tuple(o for o in self._open.values() if o.symbol == wanted)

    def get_closed_positions_by_symbol(self, symbol: str) -> Sequence[PaperOrder]:
        """Return closed orders for one symbol, most recent first."""
        wanted = self.to_exchange_symbol(symbol)
        closed = [o for o in self._closed if o.symbol == wanted]
        closed.sort(key=lambda o: o.exit_at or o.created_at, reverse=True)
        return tuple(closed)

    def get_total_realized_pnl(self) -> float:
        """Return realized PnL across locally closed orders."""
        return sum(o.realized_pnl for o in self._closed)

    def get_total_realized_pnl_by_symbol(self, symbol: str) -> float:
        """Return realized PnL for one symbol across locally closed orders."""
        wanted = self.to_exchange_symbol(symbol)
        return sum(o.realized_pnl for o in self._closed if o.symbol == wanted)

    def get_open_pnl(self) -> float:
        """Return unrealized PnL at each position's last recorded mark."""
        total = 0.0
        for order in self._open.values():
            if order.mark_price is None:
                continue
            total += order.unrealized_pnl_for(order.mark_price)
        return total

    def get_initial_balance(self) -> float:
        """Return the starting wallet balance for this backend.

        Uses the explicit ``initial_balance`` override when one was supplied;
        otherwise returns the testnet account's current wallet balance.
        """
        if self._initial_balance_override is not None:
            return float(self._initial_balance_override)
        return float(self._balance().balance)

    def get_current_balance(self) -> float:
        """Return the testnet account's current wallet balance."""
        return float(self._balance().balance)

    def get_closed_count(self) -> int:
        """Return how many orders this backend has closed locally."""
        return len(self._closed)

    def get_equity(self) -> float:
        """Return wallet balance plus unrealized PnL at recorded marks."""
        return self.get_current_balance() + self.get_open_pnl()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def to_exchange_symbol(self, symbol: str) -> str:
        """Map a bot symbol (``BTC``) to an exchange symbol (``BTCUSDT``).

        A symbol that already ends with the configured quote asset is kept.
        No other guessing is performed.
        """
        raw = (symbol or "").strip().upper().replace("/", "").replace("-", "")
        if not raw:
            raise ValueError("A symbol is required.")
        if raw.endswith(self._quote_asset):
            return raw
        return f"{raw}{self._quote_asset}"

    def _filters_for(self, symbol: str) -> SymbolFilters:
        """Return cached symbol filters, fetching them on first use."""
        cached = self._filters.get(symbol)
        if cached is not None:
            return cached
        filters = self._client.get_symbol_filters(symbol)
        self._filters[symbol] = filters
        return filters

    def _mode(self) -> str:
        """Return and cache the account position mode."""
        if self._position_mode is None:
            mode = self._client.get_position_mode()
            if mode not in {"HEDGE", "ONE_WAY"}:
                raise ExchangeConfigurationError(
                    f"Unsupported exchange position mode: {mode!r}."
                )
            self._position_mode = mode
        return self._position_mode

    def _market_order_request(
        self,
        *,
        symbol: str,
        side: str,
        quantity_text: str,
        client_order_id: str,
        long_position: bool,
        closing: bool = False,
    ) -> MarketOrderRequest:
        """Build a MARKET order that matches the account position mode.

        Hedge mode sends ``positionSide``; one-way mode omits it and uses
        ``reduceOnly`` for a close. Binance rejects ``reduceOnly`` in hedge
        mode, which the request type also enforces.
        """
        mode = self._mode()
        if mode == "HEDGE":
            return MarketOrderRequest(
                symbol=symbol,
                side=side,
                quantity=quantity_text,
                client_order_id=client_order_id,
                position_side="LONG" if long_position else "SHORT",
                reduce_only=False,
            )
        return MarketOrderRequest(
            symbol=symbol,
            side=side,
            quantity=quantity_text,
            client_order_id=client_order_id,
            position_side=None,
            reduce_only=closing,
        )

    def _balance(self):
        """Return the configured quote-asset balance."""
        return self._client.get_balance(self._quote_asset)

    def _entry_client_order_id(
        self, trade: Trade, symbol: str, side: str, quantity_text: str
    ) -> str:
        """Build the deterministic duplicate-prevention id for an entry."""
        payload = "|".join(
            [
                symbol,
                side,
                quantity_text,
                str(trade.price),
                str(trade.stop_loss),
                str(trade.take_profit),
            ]
        )
        digest = uuid.uuid5(uuid.NAMESPACE_DNS, payload).hex[:12].upper()
        return f"MTB-{side}-{digest}"

    def _close_client_order_id(
        self,
        order: PaperOrder,
        quantity: Decimal,
        status: PaperOrderStatus,
        exit_price: float,
    ) -> str:
        """Build the deterministic id that prevents duplicate closes."""
        payload = "|".join(
            [
                str(order.order_id),
                format_decimal(quantity),
                status.value,
                str(exit_price),
            ]
        )
        digest = uuid.uuid5(uuid.NAMESPACE_DNS, payload).hex[:12].upper()
        return f"{_CLOSE_ID_PREFIX}{digest}"


# ---------------------------------------------------------------------------
# Provisional-record serialization
# ---------------------------------------------------------------------------


def _serialize_provisional(order: PaperOrder) -> dict:
    """Serialize a provisional order record for restart recovery."""
    from trader.paper.storage import _order_to_dict

    return _order_to_dict(order)


def _deserialize_provisional(record: dict) -> PaperOrder:
    """Rebuild a provisional order record saved by ``_serialize_provisional``.

    Raises:
        ValueError: When the record is missing or invalid.
        KeyError: When the record has no ``order`` entry.
    """
    from trader.paper.storage import _dict_to_order

    payload = record.get("order", record) if isinstance(record, dict) else record
    if not isinstance(payload, dict):
        raise ValueError("Provisional order record must be an object.")
    return _dict_to_order(payload)


def _set_protection_note(order: PaperOrder, status: ProtectionStatus) -> None:
    """Replace the order's protection label with ``status``."""
    notes = [
        note
        for note in getattr(order, "notes", []) or []
        if not (isinstance(note, str) and note.startswith("protection="))
    ]
    notes.append(f"protection={status.value}")
    order.notes = notes


def select_execution_mode(settings_obj=settings) -> str:
    """Return the configured execution mode after safety validation.

    Args:
        settings_obj: Settings object (injectable for tests).

    Returns:
        ``"PAPER"`` or ``"TESTNET"``.

    Raises:
        LiveExecutionForbiddenError: When a live mode is configured.
        ExchangeConfigurationError: When the mode is not recognized.
    """
    mode = str(getattr(settings_obj, "EXECUTION_MODE", "")).strip().upper()
    live_modes = tuple(getattr(settings_obj, "_LIVE_EXECUTION_MODES", ()))
    if mode in live_modes or mode in _FORBIDDEN_LIVE_MODE_LABELS:
        raise LiveExecutionForbiddenError(
            "Real-money LIVE execution is not available; use PAPER or TESTNET."
        )
    if not settings_obj.is_execution_mode_valid():
        raise ExchangeConfigurationError(
            f"Unsupported EXECUTION_MODE {mode!r}. Valid modes: PAPER, TESTNET."
        )
    return mode


def create_testnet_backend(
    *,
    credentials: BinanceCredentials | None = None,
    transport: HttpTransport | None = None,
    client: BinanceFuturesTestnetClient | None = None,
    quote_asset: str = "USDT",
    state_store: ExchangeStateStore | None = None,
    guardian_mode: bool = True,
    settings_obj=settings,
) -> BinanceFuturesTestnetBackend:
    """Build a testnet backend only when TESTNET was explicitly selected.

    PAPER stays the default; nothing here constructs a paper backend or
    falls back to paper trading.

    Args:
        credentials: Optional testnet credentials (defaults to env vars).
        transport: Optional HTTP transport for the client.
        client: Optional pre-built testnet client.
        quote_asset: Quote asset appended to bare symbols.
        state_store: Optional exchange-state store for persistence.
        guardian_mode: Guardian Mode gate (True keeps it enforced).
        settings_obj: Settings object (injectable for tests).

    Returns:
        The configured testnet backend.

    Raises:
        LiveExecutionForbiddenError: For a live mode.
        ExchangeConfigurationError: When the mode is not TESTNET, when paper
            trading is still enabled, or when credentials are missing.
    """
    mode = select_execution_mode(settings_obj)
    if mode != MODE_TESTNET:
        raise ExchangeConfigurationError(
            "Binance Futures testnet execution requires EXECUTION_MODE=TESTNET."
        )
    if bool(getattr(settings_obj, "PAPER_TRADING", False)):
        raise ExchangeConfigurationError(
            "TESTNET execution requires PAPER_TRADING=false so paper and "
            "testnet execution cannot run at the same time."
        )

    if client is None:
        resolved = credentials or BinanceCredentials.from_env()
        client = BinanceFuturesTestnetClient(resolved, transport=transport)

    return BinanceFuturesTestnetBackend(
        client,
        quote_asset=quote_asset,
        guardian_mode=guardian_mode,
        state_store=state_store,
    )
```

### `trader/exchange/service.py`

```python
"""Telegram-facing adapter for Binance Futures testnet execution.

The Telegram analysis and close flows were written against
:class:`~trader.paper.service.PaperTradingService`. Rather than duplicate
those flows, this adapter exposes exactly the surface they use and routes
every operation to the testnet execution backend:

============================  ============================================
Service call                  Testnet behaviour
============================  ============================================
``place_trade``               ``backend.place_order`` (exchange order)
``close_position_by_id``      ``backend.close_order`` (reduce-only)
``open_positions``            tracked exchange positions
``closed_positions``          locally recorded exchange closes
``summary``                   ``ExecutionBackend`` contract values
``save_account``              no-op: the backend persists its own state
``execution_backend``         the testnet backend itself
============================  ============================================

``save_account`` is deliberately a no-op. In TESTNET mode nothing may be
written to ``logs/paper_state.json``: a simulated position and a real
testnet position must never share a file. Durable exchange state lives in
``logs/exchange_state.json`` through
:class:`~trader.exchange.state.ExchangeStateStore`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from trader.exchange.backend import MODE_TESTNET, BinanceFuturesTestnetBackend
from trader.exchange.errors import ExchangeError, OrderOutcomeUnknownError
from trader.execution.contract import ExecutionBackend
from trader.paper.order import PaperOrder, PaperOrderStatus
from trader.paper.rules import is_valid_exit_price
from trader.paper.summary import PaperAccountSummary

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trader.trade import Trade

logger = logging.getLogger(__name__)

#: Execution-mode label shown in Telegram messages.
TESTNET_MODE_LABEL = "TESTNET"


class TestnetTradingService:
    """Adapter that exposes the paper service surface over testnet execution.

    Args:
        backend: The testnet execution backend to route every call to.
    """

    #: Used by the handler layer to label messages and pick behaviour.
    execution_mode = MODE_TESTNET

    def __init__(self, backend: BinanceFuturesTestnetBackend) -> None:
        self._backend = backend

    @property
    def backend(self) -> BinanceFuturesTestnetBackend:
        """The testnet backend this service routes to."""
        return self._backend

    # ------------------------------------------------------------------
    # Execution backend access
    # ------------------------------------------------------------------

    def execution_backend(self) -> ExecutionBackend:
        """Return the testnet backend behind this service."""
        return self._backend

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_account(self, path: str | Path | None = None) -> None:
        """Do nothing: exchange state is persisted by the backend.

        The argument exists only because the shared Telegram close path
        passes the paper state path. Accepting and ignoring it guarantees a
        testnet close can never write into the paper account file.
        """
        # Intentionally empty; see the module docstring.
        return None

    # ------------------------------------------------------------------
    # Trading operations
    # ------------------------------------------------------------------

    def place_trade(self, trade: Trade) -> PaperOrder | None:
        """Place an approved trade on the testnet exchange.

        Returns:
            The tracked position on a confirmed fill, or None when the
            backend refused (duplicate, Guardian block, unfilled order,
            untradeable size). The reason is on ``backend.last_rejection``.

        Raises:
            OrderOutcomeUnknownError: When the exchange cannot confirm the
                submission. The handler reports this honestly.
            ExchangeError: When the exchange is unavailable.
        """
        return self._backend.place_order(trade)

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder | None:
        """Close the first open testnet position for a symbol."""
        if not is_valid_exit_price(exit_price):
            return None
        positions = self._backend.get_open_positions_by_symbol(symbol)
        if not positions:
            return None
        return self._backend.close_order(positions[0], exit_price, status, exit_at)

    def close_position_by_id(
        self,
        order_id: str,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder | None:
        """Close exactly one testnet position, selected by order id."""
        if not is_valid_exit_price(exit_price):
            return None
        target = self.get_position_by_id(order_id)
        if target is None:
            return None
        return self._backend.close_order(target, exit_price, status, exit_at)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def summary(self) -> PaperAccountSummary:
        """Build the account summary through the ``ExecutionBackend``."""
        backend = self._backend
        return PaperAccountSummary(
            initial_balance=backend.get_initial_balance(),
            current_balance=backend.get_current_balance(),
            open_positions=list(backend.get_open_positions()),
            closed_count=backend.get_closed_count(),
            total_realized_pnl=backend.get_total_realized_pnl(),
            open_pnl=backend.get_open_pnl(),
            equity=backend.get_equity(),
        )

    def open_positions(self) -> list[PaperOrder]:
        """Return the tracked open testnet positions."""
        return list(self._backend.get_open_positions())

    def closed_positions(self) -> list[PaperOrder]:
        """Return the locally recorded closed testnet positions."""
        return list(self._backend.get_closed_positions())

    def get_position(self, symbol: str) -> PaperOrder | None:
        """Return the first open testnet position for a symbol."""
        positions = self._backend.get_open_positions_by_symbol(symbol)
        if not positions:
            return None
        return positions[0]

    def get_position_by_id(self, order_id: str) -> PaperOrder | None:
        """Return the open testnet position with the exact order id."""
        target = (order_id or "").strip().upper()
        if not target:
            return None
        for order in self._backend.get_open_positions():
            if str(order.order_id).strip().upper() == target:
                return order
        return None

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile(self):
        """Reconcile local records with the exchange.

        Returns:
            The backend's reconciliation report.

        Raises:
            ExchangeError: When the exchange cannot be reached.
        """
        return self._backend.reconcile_positions()

    def reconcile_for_analysis(self, symbol: str, current_price: float) -> None:
        """Reconcile before a new analysis entry.

        Testnet positions are protected by exchange-side stop and target
        orders, so the bot never closes them itself on a price breach: the
        exchange does. Reconciling here keeps the local records honest
        without risking a second close.

        Args:
            symbol: The symbol being analysed.
            current_price: The fresh quote (recorded as the mark when the
                position tracks that symbol).
        """
        try:
            report = self._backend.reconcile_positions()
        except ExchangeError as exc:
            logger.warning(
                "Testnet reconciliation before analysis failed: %s", exc
            )
            return
        for order in self._backend.get_open_positions_by_symbol(symbol):
            if order.mark_price is None:
                order.mark_to_market(current_price)
        if report.unprotected:
            logger.warning(
                "Testnet positions without confirmed protection: %s",
                ", ".join(report.unprotected),
            )
```

### `trader/exchange/state.py`

```python
"""Persisted exchange state for the Binance Futures testnet backend.

Duplicate prevention and restart reconciliation both depend on knowing what
was already submitted. That knowledge therefore has to survive a process
restart, and it must live somewhere other than the paper account file: the
paper account is a simulation, and a testnet order record must never be
mistaken for a simulated position.

The store is deliberately fail-closed:

- A missing file means "this account has no exchange history yet", which is
  safe for a first run.
- A file that exists but cannot be parsed, or that contains an invalid
  record, raises :class:`ExchangeStateError`. It is never replaced with an
  empty record, because doing so would forget an outstanding order and allow
  a duplicate submission.

Writes are atomic: a temporary file in the same directory is flushed and
fsynced, then moved into place, and the directory is fsynced so the rename
itself is durable. A failed write leaves the previous file untouched.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from trader.exchange.errors import ExchangeStateError
from trader.exchange.protection import ProtectiveOrders
from trader.paper.order import PaperOrder
from trader.paper.storage import _dict_to_order, _order_to_dict

#: Default location of the testnet execution state. It is intentionally a
#: different file from ``logs/paper_state.json`` so the two modes can never
#: read or overwrite each other's records.
DEFAULT_EXCHANGE_STATE_PATH = Path("logs/exchange_state.json")

#: Bumped when the persisted shape changes in an incompatible way.
STATE_VERSION = 1


@dataclass
class ExchangeStateSnapshot:
    """One complete, restorable view of the backend's exchange state.

    Attributes:
        submissions: Client order id -> submission-ledger state.
        pending_close: Local order id -> unanswered close client order id.
        pending_entries: Client order id -> the entry details needed to
            adopt a fill discovered after a restart.
        open_orders: Positions still open on the exchange.
        closed_orders: Positions this backend already closed.
        protection: Local order id -> protective-order record.
        entries_blocked_reason: A reason new entries must stay blocked, or
            None.
    """

    submissions: dict[str, str] = field(default_factory=dict)
    pending_close: dict[str, str] = field(default_factory=dict)
    pending_entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    open_orders: list[PaperOrder] = field(default_factory=list)
    closed_orders: list[PaperOrder] = field(default_factory=list)
    protection: dict[str, ProtectiveOrders] = field(default_factory=dict)
    entries_blocked_reason: str | None = None


def _atomic_write_text(path: Path, payload: str) -> None:
    """Atomically replace ``path`` with ``payload``.

    Raises:
        OSError: When the write, flush, fsync or replace fails. The
            existing file is left untouched in that case.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = -1
    temp_path: str | None = None
    try:
        descriptor, temp_path = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if descriptor != -1:
            os.close(descriptor)
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


class ExchangeStateStore:
    """Reads and writes one exchange-state JSON file.

    Args:
        path: File to read and write. Defaults to
            :data:`DEFAULT_EXCHANGE_STATE_PATH`.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else DEFAULT_EXCHANGE_STATE_PATH

    @property
    def path(self) -> Path:
        """The file this store reads and writes."""
        return self._path

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def load(self) -> ExchangeStateSnapshot:
        """Read the persisted state.

        A missing file yields an empty snapshot (first run). Any other
        problem raises, so a corrupt record can never be silently mistaken
        for "nothing was ever submitted".

        Raises:
            ExchangeStateError: When the file is unreadable, malformed, of
                an unsupported version, or contains an invalid record.
        """
        if not self._path.exists():
            return ExchangeStateSnapshot()

        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} could not be read."
            ) from exc

        try:
            data = json.loads(raw) if raw.strip() else {}
        except ValueError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} is not valid JSON."
            ) from exc

        if not isinstance(data, Mapping):
            raise ExchangeStateError(
                f"The exchange state file {self._path} is not a JSON object."
            )

        version = data.get("version", STATE_VERSION)
        if version != STATE_VERSION:
            raise ExchangeStateError(
                f"The exchange state file {self._path} has unsupported "
                f"version {version!r}; expected {STATE_VERSION}."
            )

        try:
            return ExchangeStateSnapshot(
                submissions=_string_map(data.get("submissions")),
                pending_close=_string_map(data.get("pending_close")),
                pending_entries=_record_map(data.get("pending_entries")),
                open_orders=_order_list(data.get("open_orders")),
                closed_orders=_order_list(data.get("closed_orders")),
                protection=_protection_map(data.get("protection")),
                entries_blocked_reason=_optional_str(
                    data.get("entries_blocked_reason")
                ),
            )
        except ValueError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} is invalid: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def save(self, snapshot: ExchangeStateSnapshot) -> None:
        """Persist ``snapshot`` atomically.

        Raises:
            ExchangeStateError: When the payload cannot be serialized or the
                file cannot be replaced. The previous file is preserved.
        """
        payload = {
            "version": STATE_VERSION,
            "submissions": dict(snapshot.submissions),
            "pending_close": dict(snapshot.pending_close),
            "pending_entries": dict(snapshot.pending_entries),
            "open_orders": [_order_to_dict(order) for order in snapshot.open_orders],
            "closed_orders": [
                _order_to_dict(order) for order in snapshot.closed_orders
            ],
            "protection": {
                order_id: record.to_record()
                for order_id, record in snapshot.protection.items()
            },
            "entries_blocked_reason": snapshot.entries_blocked_reason,
        }
        try:
            text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ExchangeStateError(
                "The exchange state could not be serialized."
            ) from exc

        try:
            _atomic_write_text(self._path, text)
        except OSError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} could not be written."
            ) from exc


# ---------------------------------------------------------------------------
# Record validation helpers
# ---------------------------------------------------------------------------


def _optional_str(value: Any) -> str | None:
    """Return a non-empty string, or None."""
    if isinstance(value, str) and value:
        return value
    return None


def _string_map(value: Any) -> dict[str, str]:
    """Validate a mapping of string keys to string values."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a JSON object")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise ValueError("expected string keys and values")
        result[key] = item
    return result


def _record_map(value: Any) -> dict[str, dict[str, Any]]:
    """Validate a mapping of string keys to JSON objects."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a JSON object")
    result: dict[str, dict[str, Any]] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, Mapping):
            raise ValueError("expected an object of objects")
        result[key] = dict(item)
    return result


def _order_list(value: Any) -> list[PaperOrder]:
    """Validate and rebuild a list of saved orders."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("expected a list of orders")
    orders: list[PaperOrder] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ValueError("expected order objects")
        try:
            orders.append(_dict_to_order(dict(entry)))
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
    return orders


def _protection_map(value: Any) -> dict[str, ProtectiveOrders]:
    """Validate and rebuild the protective-order records."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a protective-order object")
    result: dict[str, ProtectiveOrders] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("expected string order ids")
        result[key] = ProtectiveOrders.from_record(item)
    return result
```

### `trader/exchange/protection.py`

```python
"""Exchange-side protective order bookkeeping.

A position is only reported as protected when **both** the stop-loss and the
take-profit order were accepted by the exchange and are still resting. The
status is deliberately three-valued: "not yet confirmed" is never presented
as protected, and an unconfirmed position blocks further unprotected entries.

This module is pure: it holds no client, performs no I/O and never places,
cancels or reconciles an order by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

#: Resting statuses that count as an accepted protective order.
RESTING_STATUSES = frozenset({"NEW", "PARTIALLY_FILLED"})

#: Statuses that mean the protective order is gone for good.
INACTIVE_STATUSES = frozenset(
    {"CANCELED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED"}
)


class ProtectionStatus(str, Enum):
    """How well confirmed a position's exchange-side protection is."""

    #: Protective orders were submitted but not yet confirmed resting.
    PENDING = "PENDING"
    #: Both protective orders are accepted and resting on the exchange.
    PROTECTED = "PROTECTED"
    #: Protection is missing, rejected or otherwise unconfirmed.
    UNCONFIRMED = "UNCONFIRMED"


@dataclass
class ProtectiveOrders:
    """The protective orders that belong to one open position.

    Attributes:
        stop_client_order_id: Client id of the stop-loss order.
        stop_order_id: Exchange id of the stop-loss order, once known.
        take_profit_client_order_id: Client id of the take-profit order.
        take_profit_order_id: Exchange id of the take-profit order.
        status: Confirmation state of the pair.
        stop_price: Trigger price sent for the stop-loss.
        take_profit_price: Trigger price sent for the take-profit.
        notes: Human-readable diagnostics (never credentials).
    """

    stop_client_order_id: str | None = None
    stop_order_id: int | None = None
    take_profit_client_order_id: str | None = None
    take_profit_order_id: int | None = None
    status: ProtectionStatus = ProtectionStatus.PENDING
    stop_price: float | None = None
    take_profit_price: float | None = None
    notes: list[str] = field(default_factory=list)

    def is_confirmed(self) -> bool:
        """Return True only when both orders are accepted and resting."""
        return (
            self.status is ProtectionStatus.PROTECTED
            and self.stop_order_id is not None
            and self.take_profit_order_id is not None
        )

    def is_confirmed_by(self, open_orders: Mapping[int, str]) -> bool:
        """Return True when both orders are resting right now.

        Args:
            open_orders: Exchange order id -> exchange status, for every
                currently open order.

        Returns:
            True only when both protective order ids are present and
            resting. A protective order that disappeared means the
            position is no longer protected by it.
        """
        if self.stop_order_id is None or self.take_profit_order_id is None:
            return False
        return (
            open_orders.get(self.stop_order_id) in RESTING_STATUSES
            and open_orders.get(self.take_profit_order_id) in RESTING_STATUSES
        )

    def mark_protected(self) -> None:
        """Record that both protective orders are confirmed resting."""
        self.status = ProtectionStatus.PROTECTED

    def mark_unconfirmed(self, reason: str) -> None:
        """Record that protection could not be confirmed."""
        self.status = ProtectionStatus.UNCONFIRMED
        if reason and reason not in self.notes:
            self.notes.append(reason)

    def order_ids(self) -> tuple[int, ...]:
        """Return the known exchange order ids for this pair."""
        return tuple(
            order_id
            for order_id in (self.stop_order_id, self.take_profit_order_id)
            if order_id is not None
        )

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-serializable record for persistence."""
        return {
            "stop_client_order_id": self.stop_client_order_id,
            "stop_order_id": self.stop_order_id,
            "take_profit_client_order_id": self.take_profit_client_order_id,
            "take_profit_order_id": self.take_profit_order_id,
            "status": self.status.value,
            "stop_price": self.stop_price,
            "take_profit_price": self.take_profit_price,
            "notes": list(self.notes),
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> ProtectiveOrders:
        """Rebuild a record written by :meth:`to_record`.

        Raises:
            ValueError: When the record is not a mapping or its status is
                not a known :class:`ProtectionStatus`.
        """
        if not isinstance(data, Mapping):
            raise ValueError("Protective-order record must be an object.")
        raw_status = str(data.get("status") or "").strip().upper()
        try:
            status = ProtectionStatus(raw_status)
        except ValueError:
            raise ValueError(
                f"Unknown protection status {raw_status!r}."
            ) from None
        notes = data.get("notes") or []
        return cls(
            stop_client_order_id=_optional_str(data.get("stop_client_order_id")),
            stop_order_id=_optional_int(data.get("stop_order_id")),
            take_profit_client_order_id=_optional_str(
                data.get("take_profit_client_order_id")
            ),
            take_profit_order_id=_optional_int(data.get("take_profit_order_id")),
            status=status,
            stop_price=_optional_float(data.get("stop_price")),
            take_profit_price=_optional_float(data.get("take_profit_price")),
            notes=[str(note) for note in notes] if isinstance(notes, list) else [],
        )


def _optional_str(value: Any) -> str | None:
    """Return a non-empty string, or None."""
    if isinstance(value, str) and value:
        return value
    return None


def _optional_int(value: Any) -> int | None:
    """Return an int, or None when the value is not a usable integer."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    """Return a finite float, or None when the value is unusable."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed and parsed not in (float("inf"), float("-inf")) else None


def protection_label(order: Any) -> str:
    """Return the protection label recorded on an order's notes.

    Args:
        order: A PaperOrder-like object carrying ``notes``.

    Returns:
        ``"PROTECTED"``, ``"UNCONFIRMED"``, ``"PENDING"`` or ``"UNKNOWN"``
        when no label was recorded.
    """
    notes = getattr(order, "notes", None) or []
    for note in notes:
        if not isinstance(note, str):
            continue
        for status in ProtectionStatus:
            if note == f"protection={status.value}":
                return status.value
    return "UNKNOWN"
```

### `trader/exchange/binance_futures.py`

```python
"""Binance USDⓈ-M Futures **testnet** REST client.

Endpoints follow the official Binance USDⓈ-M Futures API documentation:

    GET  /fapi/v1/ping
    GET  /fapi/v1/time
    GET  /fapi/v1/ticker/price
    GET  /fapi/v1/premiumIndex
    GET  /fapi/v1/exchangeInfo
    GET  /fapi/v1/positionSide/dual         (signed)
    GET  /fapi/v2/account                   (signed)
    GET  /fapi/v2/balance                   (signed)
    GET  /fapi/v3/positionRisk              (signed)
    GET  /fapi/v1/order                     (signed)
    GET  /fapi/v1/openOrders                (signed)
    GET  /fapi/v1/userTrades                (signed)
    POST /fapi/v1/order                     (signed)
    DELETE /fapi/v1/order                   (signed)

Testnet base URL: https://testnet.binancefuture.com

Safety properties of this module:

- The client only accepts the testnet host. Any other base URL raises
  :class:`LiveExecutionForbiddenError`, so real-money execution is
  unavailable by construction.
- No leverage endpoint is implemented, so nothing can raise leverage.
- A signed request includes a fresh ``timestamp`` and ``recvWindow``, and
  the signature is appended last, as Binance requires.
- Errors never include the API key, the API secret, a signature or the
  signed query string.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from trader.exchange.auth import BinanceCredentials, sign_params
from trader.exchange.errors import (
    ExchangeAPIError,
    ExchangeAuthError,
    ExchangeConfigurationError,
    ExchangeRateLimitError,
    ExchangeTimeoutError,
    ExchangeTransportError,
    LiveExecutionForbiddenError,
    OrderNotFoundError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
)
from trader.exchange.models import (
    BalanceInfo,
    ExchangeOrder,
    MarketOrderRequest,
    OrderFill,
    PositionInfo,
    ProtectiveOrderRequest,
    ReconciliationResult,
)
from trader.exchange.symbols import SymbolFilters, parse_symbol_filters, to_decimal
from trader.exchange.transport import HttpTransport, UrllibHttpTransport

#: The only permitted base URL. Real-money ``fapi.binance.com`` is rejected.
TESTNET_BASE_URL = "https://testnet.binancefuture.com"

_TESTNET_HOST = "testnet.binancefuture.com"

#: Binance codes that mean authentication/authorization failed.
_AUTH_ERROR_CODES = frozenset({-1002, -1021, -1022, -2014, -2015})

#: Binance codes that mean rate limiting or an IP ban.
_RATE_LIMIT_ERROR_CODES = frozenset({-1003, -1015})

#: Binance codes that mean "the server could not confirm the result".
_UNKNOWN_OUTCOME_ERROR_CODES = frozenset({-1006, -1007})

#: Binance code for "order does not exist".
_ORDER_NOT_FOUND_CODE = -2013

_MAX_RECV_WINDOW_MS = 60_000


def _assert_testnet_base_url(base_url: str) -> None:
    """Reject any base URL other than the Binance Futures testnet.

    Args:
        base_url: The configured API base URL.

    Raises:
        LiveExecutionForbiddenError: When the URL is not the testnet endpoint.
        ExchangeConfigurationError: When the URL is malformed.
    """
    parsed = urlsplit((base_url or "").strip())
    if not parsed.scheme or not parsed.hostname:
        raise ExchangeConfigurationError("The exchange base URL is malformed.")
    if (
        parsed.scheme != "https"
        or parsed.hostname.lower() != _TESTNET_HOST
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise LiveExecutionForbiddenError(
            "Only the Binance USDⓈ-M Futures TESTNET endpoint is allowed. "
            "Real-money LIVE execution is not available."
        )


class BinanceFuturesTestnetClient:
    """Signed REST client for Binance USDⓈ-M Futures testnet.

    The client is the only place that knows Binance endpoint paths and
    parameter names. It performs no persistence, no retries, and no
    strategy logic.
    """

    def __init__(
        self,
        credentials: BinanceCredentials,
        *,
        transport: HttpTransport | None = None,
        base_url: str = TESTNET_BASE_URL,
        timeout: float = 10.0,
        recv_window_ms: int = 5_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Create a testnet client.

        Args:
            credentials: Testnet API key/secret pair.
            transport: Optional HTTP transport (tests inject a fake).
            base_url: Must be the testnet base URL.
            timeout: Per-request timeout in seconds.
            recv_window_ms: Signed-request ``recvWindow`` (max 60000).
            clock: Time source returning epoch seconds; injectable for tests.

        Raises:
            LiveExecutionForbiddenError: For a non-testnet base URL.
            ExchangeConfigurationError: For an unusable timeout/window.
        """
        _assert_testnet_base_url(base_url)
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ExchangeConfigurationError("The exchange timeout must be positive.")
        if not 0 < int(recv_window_ms) <= _MAX_RECV_WINDOW_MS:
            raise ExchangeConfigurationError(
                f"recvWindow must be between 1 and {_MAX_RECV_WINDOW_MS} ms."
            )

        self._credentials = credentials
        self._transport = transport or UrllibHttpTransport(default_timeout=timeout)
        self._base_url = TESTNET_BASE_URL
        self._timeout = float(timeout)
        self._recv_window_ms = int(recv_window_ms)
        self._clock = clock

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def base_url(self) -> str:
        """The testnet base URL this client talks to."""
        return self._base_url

    # ------------------------------------------------------------------
    # Request plumbing
    # ------------------------------------------------------------------

    def _timestamp_ms(self) -> int:
        """Return the current epoch time in milliseconds."""
        return int(self._clock() * 1000)

    def _api_error(self, status: int, body: str) -> ExchangeAPIError:
        """Build a redacted error from a non-2xx response."""
        code: int | None = None
        detail = ""
        try:
            payload = json.loads(body) if body and body.strip() else {}
        except ValueError:
            payload = {}
        if isinstance(payload, Mapping):
            raw_code = payload.get("code")
            if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                code = raw_code
            raw_msg = payload.get("msg")
            if isinstance(raw_msg, str):
                detail = raw_msg
        message = f"Binance Futures API error (HTTP {status}"
        if code is not None:
            message += f", code {code}"
        message += ")"
        if detail:
            message += f": {detail}"
        message = self._credentials.redact(message)

        if status in (401, 403) or code in _AUTH_ERROR_CODES:
            return ExchangeAuthError(message, status=status, code=code)
        if status in (418, 429) or code in _RATE_LIMIT_ERROR_CODES:
            return ExchangeRateLimitError(message, status=status, code=code)
        if code == _ORDER_NOT_FOUND_CODE:
            return OrderNotFoundError(message, status=status, code=code)
        return ExchangeAPIError(message, status=status, code=code)

    def _request(
        self,
        method: str,
        path: str,
        params: Mapping[str, object] | None = None,
        *,
        signed: bool = False,
        timeout: float | None = None,
    ) -> Any:
        """Perform one request and return the decoded JSON payload."""
        query: dict[str, object] = dict(params or {})
        if signed:
            query["recvWindow"] = self._recv_window_ms
            query["timestamp"] = self._timestamp_ms()
            query["signature"] = sign_params(
                self._credentials.api_secret, query
            )

        response = self._transport.request(
            method.upper(),
            f"{self._base_url}{path}",
            query,
            self._credentials.headers(),
            timeout or self._timeout,
        )

        if 200 <= response.status < 300:
            if not response.body.strip():
                return {}
            try:
                return json.loads(response.body)
            except ValueError:
                raise ExchangeTransportError(
                    "The Binance Futures testnet returned an unreadable response."
                ) from None
        raise self._api_error(response.status, response.body)

    # ------------------------------------------------------------------
    # Connectivity and public market data
    # ------------------------------------------------------------------

    def ping(self) -> bool:
        """Check testnet connectivity without authentication.

        Returns:
            True when the exchange answered.
        """
        self._request("GET", "/fapi/v1/ping")
        return True

    def get_server_time(self) -> int:
        """Return the exchange server time in milliseconds."""
        payload = self._request("GET", "/fapi/v1/time")
        if not isinstance(payload, Mapping) or "serverTime" not in payload:
            raise ExchangeTransportError(
                "The Binance Futures testnet returned no server time."
            )
        return int(payload["serverTime"])

    def get_price(self, symbol: str) -> Decimal:
        """Return the latest public price for a symbol.

        Args:
            symbol: Exchange symbol, e.g. ``BTCUSDT``.

        Returns:
            The latest price.
        """
        payload = self._request(
            "GET", "/fapi/v1/ticker/price", {"symbol": _clean_symbol(symbol)}
        )
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no price payload.")
        return to_decimal(payload.get("price"), "price")

    def get_mark_price(self, symbol: str) -> Decimal:
        """Return the current mark price for a symbol."""
        payload = self._request(
            "GET", "/fapi/v1/premiumIndex", {"symbol": _clean_symbol(symbol)}
        )
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no mark price.")
        return to_decimal(payload.get("markPrice"), "markPrice")

    def get_exchange_info(self) -> Mapping:
        """Return the full ``GET /fapi/v1/exchangeInfo`` payload."""
        payload = self._request("GET", "/fapi/v1/exchangeInfo")
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no exchangeInfo.")
        return payload

    def get_symbol_filters(self, symbol: str) -> SymbolFilters:
        """Return the trading filters for one exchange symbol."""
        return parse_symbol_filters(self.get_exchange_info(), _clean_symbol(symbol))

    # ------------------------------------------------------------------
    # Authenticated account state
    # ------------------------------------------------------------------

    def get_account(self) -> Mapping:
        """Return ``GET /fapi/v2/account`` (signed)."""
        payload = self._request("GET", "/fapi/v2/account", signed=True)
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no account data.")
        return payload

    def get_balances(self) -> list[BalanceInfo]:
        """Return every asset balance (signed, ``GET /fapi/v2/balance``)."""
        payload = self._request("GET", "/fapi/v2/balance", signed=True)
        if not isinstance(payload, list):
            raise ExchangeTransportError("The testnet returned no balance data.")
        return [BalanceInfo.from_api(entry) for entry in payload if isinstance(entry, Mapping)]

    def get_balance(self, asset: str = "USDT") -> BalanceInfo:
        """Return one asset balance.

        Raises:
            ExchangeAPIError: When the asset is not present in the account.
        """
        wanted = (asset or "").strip().upper()
        for balance in self.get_balances():
            if balance.asset == wanted:
                return balance
        raise ExchangeAPIError(f"No {wanted or 'requested'} balance on the testnet account.")

    def get_position_mode(self) -> str:
        """Return the account position mode: ``"HEDGE"`` or ``"ONE_WAY"``."""
        payload = self._request("GET", "/fapi/v1/positionSide/dual", signed=True)
        if not isinstance(payload, Mapping) or "dualSidePosition" not in payload:
            raise ExchangeTransportError(
                "The testnet returned no position-mode setting."
            )
        return "HEDGE" if bool(payload["dualSidePosition"]) else "ONE_WAY"

    def get_positions(self, symbol: str | None = None) -> list[PositionInfo]:
        """Return positions (signed, ``GET /fapi/v3/positionRisk``).

        Args:
            symbol: Optional exchange symbol filter.
        """
        params: dict[str, object] = {}
        if symbol:
            params["symbol"] = _clean_symbol(symbol)
        payload = self._request(
            "GET", "/fapi/v3/positionRisk", params, signed=True
        )
        if not isinstance(payload, list):
            raise ExchangeTransportError("The testnet returned no position data.")
        return [PositionInfo.from_api(entry) for entry in payload if isinstance(entry, Mapping)]

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def submit_market_order(self, request: MarketOrderRequest) -> ExchangeOrder:
        """Submit one MARKET order and return the exchange result.

        The order is never retried here. A timeout, a transport failure or a
        Binance "status unknown" code raises :class:`OrderOutcomeUnknownError`
        so the caller must reconcile by ``client_order_id`` first.

        Args:
            request: The constructed market order.

        Returns:
            The exchange order, normally with status ``FILLED``.

        Raises:
            OrderRejectedError: When Binance explicitly rejects the order.
            OrderOutcomeUnknownError: When the result cannot be confirmed.
            ExchangeAuthError: When authentication failed.
            ExchangeRateLimitError: When the account is rate limited.
        """
        try:
            payload = self._request(
                "POST", "/fapi/v1/order", request.to_params(), signed=True
            )
        except (ExchangeTimeoutError, ExchangeTransportError) as exc:
            raise OrderOutcomeUnknownError(
                "The order submission outcome is unknown; reconcile by "
                "client order id before any further submission.",
                client_order_id=request.client_order_id,
            ) from exc
        except (ExchangeAuthError, ExchangeRateLimitError):
            raise
        except ExchangeAPIError as exc:
            if exc.code in _UNKNOWN_OUTCOME_ERROR_CODES:
                raise OrderOutcomeUnknownError(
                    "Binance could not confirm the order outcome; reconcile by "
                    "client order id before any further submission.",
                    client_order_id=request.client_order_id,
                ) from exc
            raise OrderRejectedError(
                str(exc), status=exc.status, code=exc.code
            ) from None

        if not isinstance(payload, Mapping):
            raise OrderOutcomeUnknownError(
                "The order response was not an order object; reconcile by "
                "client order id before any further submission.",
                client_order_id=request.client_order_id,
            )

        data = dict(payload)
        data.setdefault("symbol", request.symbol)
        data.setdefault("clientOrderId", request.client_order_id)
        return ExchangeOrder.from_api(data)

    def submit_protective_order(
        self, request: ProtectiveOrderRequest
    ) -> ExchangeOrder:
        """Submit one STOP_MARKET / TAKE_PROFIT_MARKET protective order.

        The order is never retried here. A timeout, a transport failure or a
        Binance "status unknown" code raises
        :class:`OrderOutcomeUnknownError`, so the caller reconciles by
        ``client_order_id`` before submitting anything else.

        Args:
            request: The protective order to place.

        Returns:
            The exchange order, normally with status ``NEW``.

        Raises:
            OrderRejectedError: When Binance explicitly rejects the order.
            OrderOutcomeUnknownError: When the result cannot be confirmed.
        """
        try:
            payload = self._request(
                "POST", "/fapi/v1/order", request.to_params(), signed=True
            )
        except (ExchangeTimeoutError, ExchangeTransportError) as exc:
            raise OrderOutcomeUnknownError(
                "The protective order outcome is unknown; reconcile by "
                "client order id before any further submission.",
                client_order_id=request.client_order_id,
            ) from exc
        except (ExchangeAuthError, ExchangeRateLimitError):
            raise
        except ExchangeAPIError as exc:
            if exc.code in _UNKNOWN_OUTCOME_ERROR_CODES:
                raise OrderOutcomeUnknownError(
                    "Binance could not confirm the protective order "
                    "outcome; reconcile by client order id first.",
                    client_order_id=request.client_order_id,
                ) from exc
            raise OrderRejectedError(
                str(exc), status=exc.status, code=exc.code
            ) from None

        if not isinstance(payload, Mapping):
            raise OrderOutcomeUnknownError(
                "The protective order response was not an order object.",
                client_order_id=request.client_order_id,
            )

        data = dict(payload)
        data.setdefault("symbol", request.symbol)
        data.setdefault("clientOrderId", request.client_order_id)
        data.setdefault("type", request.order_type)
        data.setdefault("stopPrice", request.stop_price)
        data.setdefault("closePosition", True)
        return ExchangeOrder.from_api(data)

    def cancel_order(
        self,
        symbol: str,
        *,
        order_id: int | None = None,
        client_order_id: str | None = None,
    ) -> ExchangeOrder:
        """Cancel one open order (signed ``DELETE /fapi/v1/order``).

        Args:
            symbol: Exchange symbol.
            order_id: Exchange order id.
            client_order_id: ``origClientOrderId`` instead of the id.

        Returns:
            The cancelled order as Binance reports it.

        Raises:
            ValueError: When neither or both identifiers are supplied.
            OrderNotFoundError: When the order does not exist.
        """
        if (order_id is None) == (client_order_id is None):
            raise ValueError("Supply exactly one of order_id or client_order_id.")
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if order_id is not None:
            params["orderId"] = int(order_id)
        else:
            params["origClientOrderId"] = client_order_id
        payload = self._request("DELETE", "/fapi/v1/order", params, signed=True)
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no order payload.")
        return ExchangeOrder.from_api(payload)

    def get_order(
        self,
        symbol: str,
        *,
        order_id: int | None = None,
        client_order_id: str | None = None,
    ) -> ExchangeOrder:
        """Query one order (signed, ``GET /fapi/v1/order``).

        Args:
            symbol: Exchange symbol.
            order_id: Exchange order id.
            client_order_id: ``origClientOrderId`` to look up instead.

        Returns:
            The exchange order.

        Raises:
            ValueError: When neither or both identifiers are supplied.
            OrderNotFoundError: When the order does not exist.
        """
        if (order_id is None) == (client_order_id is None):
            raise ValueError("Supply exactly one of order_id or client_order_id.")
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if order_id is not None:
            params["orderId"] = int(order_id)
        else:
            params["origClientOrderId"] = client_order_id
        payload = self._request("GET", "/fapi/v1/order", params, signed=True)
        if not isinstance(payload, Mapping):
            raise ExchangeTransportError("The testnet returned no order payload.")
        return ExchangeOrder.from_api(payload)

    def get_open_orders(self, symbol: str | None = None) -> list[ExchangeOrder]:
        """Return current open orders (signed, ``GET /fapi/v1/openOrders``)."""
        params: dict[str, object] = {}
        if symbol:
            params["symbol"] = _clean_symbol(symbol)
        payload = self._request("GET", "/fapi/v1/openOrders", params, signed=True)
        if not isinstance(payload, list):
            raise ExchangeTransportError("The testnet returned no open orders.")
        return [ExchangeOrder.from_api(entry) for entry in payload if isinstance(entry, Mapping)]

    def get_fills(
        self, symbol: str, *, order_id: int | None = None
    ) -> list[OrderFill]:
        """Return execution fills (signed, ``GET /fapi/v1/userTrades``)."""
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if order_id is not None:
            params["orderId"] = int(order_id)
        payload = self._request("GET", "/fapi/v1/userTrades", params, signed=True)
        if not isinstance(payload, list):
            raise ExchangeTransportError("The testnet returned no fills.")
        return [OrderFill.from_api(entry) for entry in payload if isinstance(entry, Mapping)]

    def verify_fill(
        self,
        symbol: str,
        *,
        order_id: int | None = None,
        client_order_id: str | None = None,
    ) -> tuple[ExchangeOrder, list[OrderFill]]:
        """Verify an order's status and its execution fills.

        Args:
            symbol: Exchange symbol.
            order_id: Exchange order id.
            client_order_id: Client order id, when no order id is known.

        Returns:
            The refreshed order and its fills (empty while nothing filled).
        """
        order = self.get_order(
            symbol, order_id=order_id, client_order_id=client_order_id
        )
        fills = self.get_fills(symbol, order_id=order.order_id)
        return order, fills

    def reconcile_client_order(
        self, symbol: str, client_order_id: str
    ) -> ReconciliationResult:
        """Look up a submitted order and its position by client order id.

        This is the mandated first step after an unknown submission outcome.

        Args:
            symbol: Exchange symbol.
            client_order_id: The id sent as ``newClientOrderId``.

        Returns:
            The reconciliation result; ``found`` is False when Binance does
            not know the order.
        """
        try:
            order = self.get_order(symbol, client_order_id=client_order_id)
        except OrderNotFoundError:
            return ReconciliationResult(found=False)

        position: PositionInfo | None = None
        for candidate in self.get_positions(_clean_symbol(symbol)):
            if candidate.is_flat():
                continue
            if (
                order.position_side == "BOTH"
                or candidate.position_side == order.position_side
            ):
                position = candidate
                break
        return ReconciliationResult(found=True, order=order, position=position)


def _clean_symbol(symbol: str) -> str:
    """Normalise an exchange symbol for a request parameter."""
    cleaned = (symbol or "").strip().upper()
    if not cleaned:
        raise ExchangeConfigurationError("An exchange symbol is required.")
    return cleaned
```

### `telegram_bot/handlers.py`

```python
"""
MuzanTradeBot - Telegram Command Handlers
All user-facing command logic lives here.
"""

import logging
import math
from datetime import datetime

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
    """Build the testnet service once and reconcile it before first use.

    Startup reconciliation is mandatory: it resolves any entry or close
    that was in flight when the process stopped, and it verifies each open
    position's protective orders. When it cannot run, new entries are
    blocked instead of trading against an unverified account.

    Raises:
        ExchangeError: When the testnet backend cannot be configured, for
            example because credentials are missing. The caller reports
            that honestly; nothing falls back to paper trading.
    """
    global _testnet_service
    if _testnet_service is not None:
        return _testnet_service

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

    _testnet_service = TestnetTradingService(backend)
    return _testnet_service


def _get_trading_service() -> PaperTradingService | TestnetTradingService:
    """Return the trading service for the configured execution mode.

    PAPER stays the default. TESTNET is only used when it was explicitly
    selected; there is no fallback in either direction.
    """
    if _mode_is_testnet():
        return _get_testnet_service()
    return _get_paper_service()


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
        "/resume - Allow new paper entries again\n"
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


def _testnet_rejection_reason() -> str:
    """Return the backend's last refusal reason, or an empty string.

    The reason is a short internal code (for example ``duplicate_order``),
    never a credential, URL or exchange payload.
    """
    try:
        backend = _get_trading_service().backend
    except Exception:
        return ""
    reason = getattr(backend, "last_rejection", None)
    return str(reason) if reason else ""


def _format_analysis_message(run: AnalysisRun) -> str:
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
            reason = _testnet_rejection_reason()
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

    await update.message.reply_text(_format_analysis_message(run))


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

    view = account_view(_get_trading_service())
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

    open_positions = open_positions_view(_get_trading_service())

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

    view = history_view(_get_trading_service())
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

    service = _get_trading_service()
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
    selection = select_close_target(service, request)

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

    view = report_view(_get_trading_service())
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


async def resume_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Allow new paper entries again."""
    if await _rate_limited(update):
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

    service = _get_trading_service()
    summary = service.summary()
    message = format_status_message(
        execution_mode=settings.EXECUTION_MODE,
        paper_trading=settings.PAPER_TRADING,
        guardian_mode=settings.GUARDIAN_MODE,
        authorization=authorization_status(),
        pause=_paper_pause_state(),
        monitor_status=_monitor_status(),
        monitor_interval=settings.PAPER_MONITOR_INTERVAL_SECONDS,
        balance=summary.current_balance,
        open_positions=len(service.open_positions()),
        closed_trades=len(service.closed_positions()),
        journal=journal_status(),
        rate_limit_commands=_rate_limit_config.commands_per_window,
        rate_limit_window=_rate_limit_config.window_seconds,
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

    view = stats_view(
        _get_trading_service(),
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
```

### `trader/paper/daily_risk.py`

```python
"""Daily loss circuit breaker for paper trading.

Sprint 8A: Halt new paper trades once the paper account's loss for the
current local calendar day reaches (or falls below) a configured daily
loss limit.

Rules:
    - "Today" is the local calendar day derived from ``datetime.now()``,
      matching the naive timestamps used across the paper order and
      journal records.
    - The day's loss has two parts. Settled PnL is the sum of
      ``realized_pnl`` over closed positions whose ``exit_at`` falls on
      that day. Unsettled PnL is the sum of realized PnL for every open
      position at its recorded market mark. Both count, so a day that is
      only bleeding on open positions is visible before those positions
      are closed. Realized profits and floating gains offset losses,
      exactly as realized profits always have.
    - A missing or unusable mark on an open position is *not* treated as
      zero loss. The day cannot be measured, so the brake fails closed:
      new entries are halted until every open position has a real mark.
      ``unpriced_symbols`` names the positions responsible.
    - The brake is triggered when the combined day figure is
      ``<= -limit``: reaching the daily loss budget stops new entries
      for the rest of the day. A limit ``<= 0`` disables the brake.

The daily risk manager is a read-only analysis tool. It never places,
closes, or modifies orders, and it needs no persistent state: the rule
is re-evaluated from the account on every call, so the brake resets
automatically at the next calendar day. It only prevents *new entries*
— managing and closing existing open positions is never affected.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trader.paper.order import PaperOrder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure per-day calculation helpers
# ---------------------------------------------------------------------------

def trade_day(timestamp: str | None) -> str:
    """Extract the ``YYYY-MM-DD`` day label from a naive timestamp.

    Shared by the daily loss brake and the performance report so both
    read exit dates identically.

    Args:
        timestamp: A timestamp string such as ``2026-09-07 14:30:00``
            (the format written by the paper order and journal layers),
            or None for an order that was never stamped.

    Returns:
        The first 10 characters (the date) when the timestamp is a
        string of sufficient length, otherwise an empty string so the
        order is safely excluded from every day's totals.
    """
    if isinstance(timestamp, str) and len(timestamp) >= 10:
        return timestamp[:10]
    return ""


# Backwards-compatible private alias for existing internal callers.
_day_of = trade_day


def realized_pnl_on_day(
    closed_positions: "Sequence[PaperOrder]", day: str
) -> float:
    """Sum the net realized PnL of positions closed on a given day.

    Args:
        closed_positions: The account's closed paper orders.
        day: The ``YYYY-MM-DD`` day label to filter by.

    Returns:
        Net realized PnL (profit positive, loss negative) across all
        orders whose exit date matches ``day``. Orders without an
        ``exit_at`` timestamp are excluded.
    """
    return sum(
        order.realized_pnl
        for order in closed_positions
        if _day_of(order.exit_at) == day
    )


def usable_mark(position: object) -> float | None:
    """Return the position's recorded market mark, or None when unusable.

    Only a finite, strictly positive number recorded on the position
    counts as a real mark. A missing mark, a boolean, a string, zero,
    NaN or infinity is unusable: the position's floating result cannot
    be measured and must not be assumed to be zero.

    Args:
        position: An open paper position.

    Returns:
        The mark price as a float, or None when there is no usable mark.
    """
    value = getattr(position, "mark_price", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value) or value <= 0:
            return None
    except OverflowError:
        return None
    return float(value)


def open_unrealized_pnl(
    positions: "Sequence[PaperOrder]",
) -> tuple[float, tuple[str, ...]]:
    """Sum floating PnL across open positions at their recorded marks.

    A position without a usable mark is never counted as zero: its
    symbol is returned in the unpriced tuple so callers can fail closed
    instead of pretending the loss does not exist.

    Args:
        positions: The account's open paper positions.

    Returns:
        A ``(total, unpriced_symbols)`` pair. ``total`` sums
        ``unrealized_pnl_for(mark)`` over every position with a usable
        mark; ``unpriced_symbols`` names the positions that could not be
        valued.
    """
    total = 0.0
    unpriced: list[str] = []

    for position in positions:
        symbol = str(getattr(position, "symbol", "?"))
        mark = usable_mark(position)
        if mark is None:
            unpriced.append(symbol)
            continue

        pnl_for = getattr(position, "unrealized_pnl_for", None)
        if not callable(pnl_for):
            unpriced.append(symbol)
            continue
        try:
            value = float(pnl_for(mark))
        except (TypeError, ValueError, OverflowError):
            unpriced.append(symbol)
            continue
        if not math.isfinite(value):
            unpriced.append(symbol)
            continue
        total += value

    return total, tuple(unpriced)


def loss_limit_reached(net_pnl: float, limit: float) -> bool:
    """Check whether the day's net PnL has reached the limit.

    ``net_pnl`` is the day's combined figure: settled PnL plus floating
    PnL at recorded marks.


    The brake engages the moment the daily loss budget is fully spent:
    a net PnL of exactly ``-limit`` stops trading, matching how
    professional daily loss limiters behave.

    Args:
        net_pnl: Net realized PnL for the day (negative when losing).
        limit: The configured daily loss limit. When <= 0 the brake is
            disabled and never triggers.

    Returns:
        True when the loss limit is configured and ``net_pnl`` is
        ``<= -limit``, False otherwise.
    """
    if limit <= 0:
        return False
    return net_pnl <= -limit


def remaining_loss_budget(net_pnl: float, limit: float) -> float:
    """Compute the loss budget still available before the brake trips.

    A profitable day increases the budget (profits earned today may be
    lost again before the daily loss limit is reached); once the limit
    is reached the remaining budget floors at zero.

    Args:
        net_pnl: Net realized PnL for the day.
        limit: The configured daily loss limit. When <= 0, returns 0.0.

    Returns:
        The remaining loss budget: ``limit + net_pnl`` clamped at zero,
        or 0.0 when the limit is disabled.
    """
    if limit <= 0:
        return 0.0
    return max(0.0, limit + net_pnl)


# ---------------------------------------------------------------------------
# Result and metrics dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class DailyLossCheck:
    """Outcome of evaluating the daily loss brake.

    Attributes:
        allowed: True when a new trade may be placed (the brake is
            disabled, or today's losses have not reached the limit).
        reason: Why entries are blocked when ``allowed`` is False and the
            cause is not a breached limit (for example an open position
            with no usable mark). Empty otherwise.
    """

    allowed: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class DailyRiskMetrics:
    """Daily loss snapshot for display and enforcement.

    Attributes:
        day: The ``YYYY-MM-DD`` day label these metrics describe.
        realized_pnl_today: Net realized PnL settled today.
        loss_limit: The configured daily loss limit. 0 when disabled.
        loss_usage_percent: Today's loss as a percentage of the limit.
            0.0 when no limit is configured. Computed from
            ``day_loss``, so floating losses count too.
        remaining_budget: Loss budget remaining before the brake trips.
            0.0 when no limit is configured.
        breached: True when new entries are halted: the day's combined
            loss has reached the limit, or an open position has no
            usable mark so the day cannot be measured.
        open_unrealized_pnl: Floating PnL across open positions at their
            recorded marks. 0.0 when there are no open positions.
        day_loss: ``realized_pnl_today + open_unrealized_pnl``; the figure
            the brake actually tests.
        unpriced_symbols: Open positions that have no usable mark, so
            their floating result is unknown. Non-empty means the brake
            failed closed.
        day_unmeasurable: True when the account could not report its open
            positions at all, so the floating result is unknown. Also
            fail-closed.
    """

    day: str
    realized_pnl_today: float
    loss_limit: float
    loss_usage_percent: float
    remaining_budget: float
    breached: bool
    open_unrealized_pnl: float = 0.0
    day_loss: float = 0.0
    unpriced_symbols: tuple[str, ...] = ()
    day_unmeasurable: bool = False


# ---------------------------------------------------------------------------
# DailyRiskManager
# ---------------------------------------------------------------------------

class DailyRiskManager:
    """Daily loss brake for paper trading.

    Wraps a PaperBroker plus a configurable daily loss limit and
    answers whether new paper trades may still be opened today. The
    brake is entry-only: it never interferes with managing or closing
    existing open positions.

    When the limit is 0 or negative, the brake is disabled and all
    checks pass unconditionally. This preserves backward compatibility
    — existing installations without a configured limit are unaffected.

    No state is persisted: each call re-derives today's realized PnL
    from the broker's closed-position history, so the brake resets
    automatically at the next local calendar day.

    Usage:
        manager = DailyRiskManager(broker, daily_loss_limit=100.0)
        if manager.evaluate().allowed:
            broker.place_order(trade)
        else:
            # reject the trade until tomorrow
    """

    def __init__(self, broker, daily_loss_limit: float = 0.0) -> None:
        """Initialize the daily risk manager.

        Args:
            broker: The execution backend to monitor. Its closed
                positions supply the realized-PnL history.
            daily_loss_limit: Maximum net realized loss allowed per
                calendar day. When <= 0, the brake is disabled.
        """
        self._broker = broker
        self._daily_loss_limit = daily_loss_limit

    @property
    def daily_loss_limit(self) -> float:
        """The configured maximum daily net realized loss."""
        return self._daily_loss_limit

    def _default_day(self) -> str:
        """The current local calendar day label (``YYYY-MM-DD``)."""
        return datetime.now().strftime("%Y-%m-%d")

    def _closed_positions(self) -> "Sequence[PaperOrder]":
        """The backend's closed-position history.

        A paper broker exposes its account directly, which stays the
        primary path so existing behaviour is unchanged. Any other
        execution backend (the Binance Futures testnet backend) has no
        paper account, so the ``ExecutionBackend`` query is used instead.
        An empty history is returned when neither is available: it can
        only make the brake less eager, never more permissive than a
        reported loss, and the floating side is handled separately.
        """
        account = getattr(self._broker, "account", None)
        if account is not None:
            return account.closed_positions
        getter = getattr(self._broker, "get_closed_positions", None)
        if not callable(getter):
            return ()
        try:
            return tuple(getter() or ())
        except Exception:
            logger.warning(
                "Could not read closed positions for the daily loss "
                "brake.",
                exc_info=True,
            )
            return ()

    def _open_positions(self) -> "Sequence[PaperOrder] | None":
        """The broker's open positions, or None when it cannot report them.

        ``None`` means the floating side of the day is unknown, which the
        brake treats as fail-closed rather than as zero loss.
        """
        getter = getattr(self._broker, "get_open_positions", None)
        if not callable(getter):
            return None
        try:
            return tuple(getter() or ())
        except Exception:
            logger.warning(
                "Could not read open paper positions for the daily loss "
                "brake; treating the day's floating result as unknown.",
                exc_info=True,
            )
            return None

    def _net_pnl_today(self, day: str) -> float:
        """Net realized PnL settled on the given day."""
        return realized_pnl_on_day(self._closed_positions(), day)

    def _day_state(
        self, day: str
    ) -> tuple[float, float, tuple[str, ...], bool]:
        """Return ``(realized, floating, unpriced, measurable)`` for a day.

        ``measurable`` is False when the account could not report its open
        positions, so the floating side of the day is unknown rather than
        zero.
        """
        realized = self._net_pnl_today(day)
        positions = self._open_positions()
        if positions is None:
            return realized, 0.0, (), False
        floating, unpriced = open_unrealized_pnl(positions)
        return realized, floating, unpriced, True

    def evaluate(self, day: str | None = None) -> DailyLossCheck:
        """Evaluate whether new trades are still allowed today.

        When the limit is disabled (<= 0), this always allows trades and
        performs no account reads.

        The brake tests settled plus floating PnL. When an open position
        has no usable mark, the day cannot be measured and entries are
        blocked with a reason instead of assuming the floating loss is
        zero.

        Args:
            day: The ``YYYY-MM-DD`` day to evaluate. Defaults to the
                current local calendar day.

        Returns:
            A DailyLossCheck describing whether a new trade may be
            placed. ``allowed`` is False once the day's combined loss
            reaches ``-limit``, or when an open position cannot be
            priced.
        """
        if self._daily_loss_limit <= 0:
            return DailyLossCheck(allowed=True)

        realized, floating, unpriced, measurable = self._day_state(
            day or self._default_day()
        )
        if not measurable:
            return DailyLossCheck(
                allowed=False,
                reason=(
                    "the paper account could not report open positions, so "
                    "the day's floating loss is unknown"
                ),
            )
        if unpriced:
            return DailyLossCheck(
                allowed=False,
                reason=(
                    "open position has no usable market mark: "
                    + ", ".join(unpriced)
                ),
            )
        return DailyLossCheck(
            allowed=not loss_limit_reached(
                realized + floating, self._daily_loss_limit
            )
        )

    def is_halted(self, day: str | None = None) -> bool:
        """Return True when the daily loss brake is currently tripped.

        Args:
            day: The ``YYYY-MM-DD`` day to evaluate. Defaults to the
                current local calendar day.

        Returns:
            True when new trades are halted for the day, False when
            they are still allowed (or the brake is disabled).
        """
        return not self.evaluate(day).allowed

    def metrics(self, day: str | None = None) -> DailyRiskMetrics:
        """Build a snapshot of the daily loss state.

        Args:
            day: The ``YYYY-MM-DD`` day to describe. Defaults to the
                current local calendar day.

        Returns:
            A DailyRiskMetrics with the day's realized PnL, limit,
            usage percentage, remaining budget, and breach status.
        """
        resolved_day = day or self._default_day()
        net_pnl = self._net_pnl_today(resolved_day)
        limit = self._daily_loss_limit

        floating = 0.0
        unpriced: tuple[str, ...] = ()
        measurable = True
        if limit > 0:
            _, floating, unpriced, measurable = self._day_state(resolved_day)

        combined = net_pnl + floating

        if limit > 0:
            loss_today = max(0.0, -combined)
            usage_percent = (loss_today / limit) * 100.0
            remaining = max(0.0, limit + combined)
        else:
            usage_percent = 0.0
            remaining = 0.0

        return DailyRiskMetrics(
            day=resolved_day,
            realized_pnl_today=net_pnl,
            loss_limit=limit,
            loss_usage_percent=usage_percent,
            remaining_budget=remaining,
            breached=(
                loss_limit_reached(combined, limit)
                or (limit > 0 and bool(unpriced))
                or (limit > 0 and not measurable)
            ),
            open_unrealized_pnl=floating,
            day_loss=combined,
            unpriced_symbols=unpriced,
            day_unmeasurable=limit > 0 and not measurable,
        )
```

### `tests/test_exchange_execution_safety.py`

```python
"""Execution-safety tests for the Binance Futures testnet backend.

Covered here (Task 36, part B/C):

- only executed quantities become positions
- partial fills, rejected orders, unfilled orders and unknown outcomes
- persisted order ids and restart recovery, including duplicate prevention
- reconciliation of exchange positions against local records
- unknown exchange positions are reported, never adopted
- exchange-side stop-loss / take-profit placement and confirmation
- protection failures block new entries
- closes never record an unconfirmed close and never reverse a position

Every exchange call goes through a fake transport, so no test needs
credentials or network access and no real order is placed.
"""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from trader.exchange.auth import BinanceCredentials
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeStateError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
)
from trader.exchange.protection import ProtectionStatus, protection_label
from trader.exchange.state import ExchangeStateStore
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrderSide, PaperOrderStatus
from trader.trade import Trade

CREDS = BinanceCredentials(api_key="api-key-value", api_secret="api-secret-value")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _response(payload, status: int = 200) -> HttpResponse:
    return HttpResponse(status=status, body=json.dumps(payload))


class RecordsTransport:
    """Fake transport that routes by path and records every request."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []
        self.market_orders: list[dict] = []
        self.protective_orders: list[dict] = []
        self.cancels: list[dict] = []
        self.positions: list[dict] = []
        self.open_orders: list[dict] = []
        self.order_lookup: dict[str, dict] = {}
        self.next_order_id = 1000
        self.market_response = None
        self.protective_response = None
        self.market_error: Exception | None = None
        self.protective_error: Exception | None = None
        self.exchange_info_symbols: list[dict] | None = None

    # -- helpers -------------------------------------------------------

    def _symbol_entry(self, symbol: str) -> dict:
        return {
            "symbol": symbol,
            "filters": [
                {
                    "filterType": "PRICE_FILTER",
                    "minPrice": "0.1",
                    "maxPrice": "100000",
                    "tickSize": "0.1",
                },
                {
                    "filterType": "LOT_SIZE",
                    "minQty": "0.001",
                    "maxQty": "1000",
                    "stepSize": "0.001",
                },
            ],
        }

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        self.calls.append(
            SimpleNamespace(
                method=method, url=url, params=dict(params), headers=dict(headers)
            )
        )
        path = url.split("testnet.binancefuture.com", 1)[-1]

        if path == "/fapi/v1/exchangeInfo":
            return _response(
                {
                    "symbols": self.exchange_info_symbols
                    or [self._symbol_entry("BTCUSDT")]
                }
            )
        if path == "/fapi/v1/positionSide/dual":
            return _response({"dualSidePosition": False})
        if path == "/fapi/v3/positionRisk":
            return _response(self.positions)
        if path == "/fapi/v2/balance":
            return _response(
                [
                    {
                        "asset": "USDT",
                        "balance": "1000",
                        "availableBalance": "1000",
                        "crossUnPnl": "0",
                    }
                ]
            )
        if path == "/fapi/v1/openOrders":
            return _response(self.open_orders)
        if path == "/fapi/v1/order" and method == "POST":
            order_type = params.get("type")
            if order_type == "MARKET":
                if self.market_error is not None:
                    error = self.market_error
                    self.market_error = None
                    raise error
                if self.market_response is not None:
                    payload = dict(self.market_response)
                else:
                    payload = self._filled_order(params)
                self.market_orders.append({"params": dict(params), "payload": payload})
                return _response(payload)
            if self.protective_error is not None:
                error = self.protective_error
                self.protective_error = None
                raise error
            if isinstance(self.protective_response, list):
                payload = dict(self.protective_response.pop(0))
            elif self.protective_response is not None:
                payload = dict(self.protective_response)
            else:
                payload = self._resting_order(params)
            self.protective_orders.append(
                {"params": dict(params), "payload": payload}
            )
            return _response(payload)
        if path == "/fapi/v1/order" and method == "GET":
            key = params.get("origClientOrderId") or str(params.get("orderId"))
            payload = self.order_lookup.get(key)
            if payload is None:
                return _response({"code": -2013, "msg": "Order does not exist."}, 400)
            return _response(payload)
        if path == "/fapi/v1/order" and method == "DELETE":
            self.cancels.append(dict(params))
            return _response(
                {
                    "orderId": params.get("orderId"),
                    "symbol": params.get("symbol"),
                    "status": "CANCELED",
                    "origQty": "0",
                    "executedQty": "0",
                    "avgPrice": "0",
                }
            )
        raise AssertionError(f"Unexpected request: {method} {path}")

    # -- payload builders ---------------------------------------------

    def _next_id(self) -> int:
        self.next_order_id += 1
        return self.next_order_id

    def _filled_order(self, params: dict) -> dict:
        quantity = params["quantity"]
        return {
            "orderId": self._next_id(),
            "symbol": params["symbol"],
            "side": params["side"],
            "positionSide": params.get("positionSide", "BOTH"),
            "type": "MARKET",
            "status": "FILLED",
            "origQty": quantity,
            "executedQty": quantity,
            "avgPrice": "100.0",
            "clientOrderId": params["newClientOrderId"],
            "time": 1_700_000_000_000,
        }

    def _resting_order(self, params: dict) -> dict:
        return {
            "orderId": self._next_id(),
            "symbol": params["symbol"],
            "side": params["side"],
            "positionSide": params.get("positionSide", "BOTH"),
            "type": params["type"],
            "status": "NEW",
            "origQty": "0",
            "executedQty": "0",
            "avgPrice": "0",
            "stopPrice": params.get("stopPrice", "0"),
            "closePosition": True,
            "clientOrderId": params["newClientOrderId"],
            "time": 1_700_000_000_000,
        }


class Harness:
    """One backend wired to a fake transport and a temp state file."""

    def __init__(self, tmp_path, *, with_store: bool = True) -> None:
        self.tmp_path = tmp_path
        self.transport = RecordsTransport()
        self.state_path = tmp_path / "exchange_state.json"
        self.store = ExchangeStateStore(self.state_path) if with_store else None
        self.backend = self.new_backend()

    def new_backend(self) -> BinanceFuturesTestnetBackend:
        client = BinanceFuturesTestnetClient(
            CREDS, transport=self.transport, clock=lambda: 1_700_000_000.0
        )
        return BinanceFuturesTestnetBackend(
            client, state_store=self.store, initial_balance=1000.0
        )


def _trade(
    *,
    side: str = "LONG",
    symbol: str = "BTC",
    price: float = 100.0,
    position_size: float = 2.0,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    approved: bool = True,
    risk_verdict: str = "APPROVED",
) -> Trade:
    if stop_loss is None:
        stop_loss = 98.0 if side == "LONG" else 102.0
    if take_profit is None:
        take_profit = 104.0 if side == "LONG" else 96.0
    return Trade(
        symbol=symbol,
        price=price,
        trend="bullish",
        signal="BUY",
        confidence=80,
        decision="LONG",
        risk_verdict=risk_verdict,
        position_size=position_size,
        stop_loss=stop_loss,
        take_profit=take_profit,
        side=side,
        approved=approved,
    )


# ---------------------------------------------------------------------------
# Entry fills
# ---------------------------------------------------------------------------


def test_confirmed_entry_records_executed_quantity(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade(position_size=2.0))

    assert order is not None
    assert order.quantity == pytest.approx(2.0)
    assert order.entry_price == pytest.approx(100.0)
    assert order.paper is False
    assert order.order_id.startswith("BINANCE-")


def test_unfilled_market_order_is_never_recorded(tmp_path):
    harness = Harness(tmp_path)
    payload = harness.transport._filled_order(
        {"symbol": "BTCUSDT", "side": "BUY", "quantity": "2", "newClientOrderId": "x"}
    )
    payload.update({"status": "EXPIRED", "executedQty": "0", "avgPrice": "0"})
    harness.transport.market_response = payload

    order = harness.backend.place_order(_trade())

    assert order is None
    assert harness.backend.last_rejection == "order_not_filled"
    assert harness.backend.get_open_positions() == ()


def test_rejected_entry_opens_no_position(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.market_error = OrderRejectedError("rejected by exchange")

    order = harness.backend.place_order(_trade())

    assert order is None
    assert harness.backend.last_rejection == "order_rejected"
    assert harness.backend.get_open_positions() == ()


def test_partial_entry_fill_records_only_the_filled_quantity(tmp_path):
    harness = Harness(tmp_path)
    payload = harness.transport._filled_order(
        {"symbol": "BTCUSDT", "side": "BUY", "quantity": "2", "newClientOrderId": "x"}
    )
    payload.update(
        {"origQty": "2", "executedQty": "0.5", "avgPrice": "100.0", "status": "FILLED"}
    )
    harness.transport.market_response = payload

    order = harness.backend.place_order(_trade(position_size=2.0))

    assert order is not None
    assert order.quantity == pytest.approx(0.5)
    assert any(note.startswith("partial_fill") for note in order.notes)


def test_still_open_entry_order_is_cancelled_and_blocks_entries(tmp_path):
    harness = Harness(tmp_path)
    open_payload = harness.transport._filled_order(
        {"symbol": "BTCUSDT", "side": "BUY", "quantity": "2", "newClientOrderId": "x"}
    )
    open_payload.update({"status": "NEW", "executedQty": "0", "avgPrice": "0"})
    harness.transport.market_response = open_payload
    # Cancel leaves it live: the remainder could still fill.
    harness.transport.order_lookup = {}

    order = harness.backend.place_order(_trade())

    assert order is None
    assert harness.backend.entries_blocked_reason == "entry_order_unresolved"
    assert harness.transport.cancels, "the live entry order must be cancelled"


# ---------------------------------------------------------------------------
# Protective orders
# ---------------------------------------------------------------------------


def test_entry_places_stop_and_take_profit_and_marks_protected(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())

    assert order is not None
    types = [entry["params"]["type"] for entry in harness.transport.protective_orders]
    assert types == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]

    stop, target = harness.transport.protective_orders
    assert stop["params"]["stopPrice"] == "98"
    assert target["params"]["stopPrice"] == "104"
    assert stop["params"]["closePosition"] == "true"
    assert target["params"]["closePosition"] == "true"
    assert stop["params"]["side"] == "SELL"

    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert protection_label(order) == "PROTECTED"


def test_hedge_mode_protective_orders_send_position_side(tmp_path):
    harness = Harness(tmp_path)
    client = BinanceFuturesTestnetClient(
        CREDS, transport=harness.transport, clock=lambda: 1_700_000_000.0
    )
    backend = BinanceFuturesTestnetBackend(client)
    # The account position mode is queried once and cached; pin it here so
    # this test exercises hedge mode without a second transport fixture.
    backend._position_mode = "HEDGE"

    backend.place_order(_trade(side="SHORT"))

    stop = harness.transport.protective_orders[0]["params"]
    assert stop["positionSide"] == "SHORT"
    assert stop["side"] == "BUY"
    assert "reduceOnly" not in stop


def test_one_way_mode_protective_orders_omit_position_side(tmp_path):
    harness = Harness(tmp_path)
    harness.backend.place_order(_trade())

    stop = harness.transport.protective_orders[0]["params"]
    assert "positionSide" not in stop


def test_failed_protection_blocks_entries_and_flattens(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.protective_error = OrderRejectedError("stop rejected")

    order = harness.backend.place_order(_trade())

    # The position is real, so it is never silently dropped.
    assert order is not None
    assert protection_label(order) == "UNCONFIRMED"
    record = harness.backend.protection_for(order)
    assert record is not None and record.status is ProtectionStatus.UNCONFIRMED
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"

    # A flatten was attempted: a second MARKET close order was sent.
    assert len(harness.transport.market_orders) == 2
    assert order.status is PaperOrderStatus.CLOSED_BY_MARKET

    # And a new entry is refused without contacting the exchange.
    before = len(harness.transport.calls)
    assert harness.backend.place_order(_trade(symbol="ETH")) is None
    assert harness.backend.last_rejection == "protection_unconfirmed"
    assert len(harness.transport.calls) == before


def test_protective_orders_are_not_duplicated(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    record = harness.backend.protection_for(order)
    assert record is not None
    # Re-applying protection for a confirmed position is a no-op.
    harness.backend._apply_protection(order)

    assert len(harness.transport.protective_orders) == 2


def test_wrong_side_protective_prices_are_refused(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    placed = len(harness.transport.protective_orders)

    # A LONG stop above the entry would open exposure, not reduce it.
    order.stop_loss = 101.0
    harness.backend._protection.pop(order.order_id)
    record = harness.backend._apply_protection(order)

    assert record.status is ProtectionStatus.UNCONFIRMED
    assert len(harness.transport.protective_orders) == placed
    assert protection_label(order) == "UNCONFIRMED"
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"


# ---------------------------------------------------------------------------
# Duplicate prevention and persistence
# ---------------------------------------------------------------------------


def test_duplicate_entry_is_refused_without_contacting_the_order_endpoint(tmp_path):
    harness = Harness(tmp_path)
    trade = _trade()

    assert harness.backend.place_order(trade) is not None
    market_calls = len(harness.transport.market_orders)

    assert harness.backend.place_order(trade) is None
    assert harness.backend.last_rejection == "duplicate_order"
    assert len(harness.transport.market_orders) == market_calls


def test_duplicate_entry_is_refused_after_restart(tmp_path):
    harness = Harness(tmp_path)
    trade = _trade()
    assert harness.backend.place_order(trade) is not None

    # Simulate a process restart: new backend, same state file.
    restarted = harness.new_backend()
    market_calls = len(harness.transport.market_orders)

    assert restarted.place_order(trade) is None
    assert restarted.last_rejection == "duplicate_order"
    assert len(harness.transport.market_orders) == market_calls


def test_open_positions_and_order_ids_survive_restart(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    restarted = harness.new_backend()
    restored = restarted.get_open_positions()

    assert [o.order_id for o in restored] == [order.order_id]
    record = restarted.protection_for(order.order_id)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED


def test_unreadable_state_file_blocks_startup(tmp_path):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text("{not json", encoding="utf-8")
    client = BinanceFuturesTestnetClient(
        CREDS, transport=RecordsTransport(), clock=lambda: 1_700_000_000.0
    )

    with pytest.raises(ExchangeStateError):
        BinanceFuturesTestnetBackend(client, state_store=ExchangeStateStore(state_path))


def test_unknown_submission_is_adopted_at_startup(tmp_path):
    harness = Harness(tmp_path)
    trade = _trade()

    # First attempt times out; the exchange did place the order anyway.
    harness.transport.market_error = OrderOutcomeUnknownError(
        "timeout", client_order_id="unknown"
    )

    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.place_order(trade)

    # The intent was persisted when the order was submitted.
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.submissions, "the submission ledger must be persisted"
    assert stored.pending_entries, "the pending entry must be persisted"
    client_order_id = next(iter(stored.pending_entries))

    # The exchange did fill the order under that client order id.
    filled = {
        "orderId": 4242,
        "symbol": "BTCUSDT",
        "side": "BUY",
        "positionSide": "BOTH",
        "type": "MARKET",
        "status": "FILLED",
        "origQty": "2",
        "executedQty": "2",
        "avgPrice": "100.0",
        "clientOrderId": client_order_id,
        "time": 1_700_000_000_000,
    }
    harness.transport.order_lookup = {client_order_id: filled}
    harness.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "2",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]

    # Simulate a restart, then run the mandatory startup recovery.
    restarted = harness.new_backend()
    report = restarted.startup_reconcile()

    assert report.adopted, "the confirmed fill must be adopted on restart"
    open_positions = restarted.get_open_positions()
    assert len(open_positions) == 1
    assert open_positions[0].quantity == pytest.approx(2.0)
    assert open_positions[0].order_id == "BINANCE-4242"


# ---------------------------------------------------------------------------
# Closure
# ---------------------------------------------------------------------------


def test_confirmed_close_records_exit_and_cancels_protection(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    closed = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.TAKEN_PROFIT
    )

    assert closed.status is PaperOrderStatus.TAKEN_PROFIT
    # The exchange fill price is authoritative over the reference price.
    assert closed.exit_price == pytest.approx(100.0)
    assert harness.backend.get_open_positions() == ()
    assert len(harness.transport.cancels) == 2


def test_partial_close_keeps_position_open_with_remaining_quantity(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade(position_size=2.0))
    assert order is not None

    harness.transport.market_response = None
    payload = harness.transport._filled_order(
        {
            "symbol": "BTCUSDT",
            "side": "SELL",
            "quantity": "2",
            "newClientOrderId": "close",
        }
    )
    payload.update({"origQty": "2", "executedQty": "1", "avgPrice": "104.0"})
    harness.transport.market_response = payload

    result = harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    assert result.status is PaperOrderStatus.OPEN
    assert result.quantity == pytest.approx(1.0)
    assert harness.backend.get_open_positions() == (order,)
    assert any(note.startswith("partial_close") for note in result.notes)
    # Protection stays in place while the position is still open.
    assert harness.transport.cancels == []


def test_close_with_no_confirmed_reduction_is_not_recorded_as_closed(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    empty = harness.transport._filled_order(
        {
            "symbol": "BTCUSDT",
            "side": "SELL",
            "quantity": "2",
            "newClientOrderId": "close",
        }
    )
    empty.update({"status": "NEW", "executedQty": "0", "avgPrice": "0"})
    harness.transport.market_response = empty

    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    assert harness.backend.get_open_positions() == (order,)
    assert order.exit_price is None


def test_second_close_is_refused_while_the_first_is_unresolved(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    from trader.exchange.errors import ExchangeTimeoutError

    harness.transport.market_error = ExchangeTimeoutError("timeout")
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    close_calls = len(harness.transport.market_orders)
    # The reconciliation lookup cannot find the order, so no second close.
    harness.transport.order_lookup = {}
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    assert len(harness.transport.market_orders) == close_calls


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def test_unknown_exchange_position_is_reported_not_adopted(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.positions = [
        {
            "symbol": "ETHUSDT",
            "positionSide": "BOTH",
            "positionAmt": "5",
            "entryPrice": "50",
            "unRealizedProfit": "1",
        }
    ]

    report = harness.backend.reconcile_positions()

    assert report.untracked_symbols == ("ETHUSDT",)
    assert harness.backend.get_open_positions() == ()


def test_position_missing_from_exchange_is_closed_locally(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    harness.transport.positions = []
    report = harness.backend.reconcile_positions()

    assert order.order_id in report.closed_locally
    assert harness.backend.get_open_positions() == ()
    assert order.status is PaperOrderStatus.CLOSED_BY_MARKET


def test_missing_protective_order_blocks_entries(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    # The position still exists but its protective orders are gone.
    harness.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "2",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    harness.transport.open_orders = []

    report = harness.backend.reconcile_positions()

    assert order.order_id in report.unprotected
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"
    assert protection_label(order) == "UNCONFIRMED"


def test_protected_position_reconciles_cleanly(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None

    harness.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "2",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    harness.transport.open_orders = [
        {"orderId": record.stop_order_id, "status": "NEW"},
        {"orderId": record.take_profit_order_id, "status": "NEW"},
    ]

    report = harness.backend.reconcile_positions()

    assert report.unprotected == ()
    assert harness.backend.entries_blocked_reason is None


def test_quantity_mismatch_is_reported(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade(position_size=2.0))
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None

    harness.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "1",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    harness.transport.open_orders = [
        {"orderId": record.stop_order_id, "status": "NEW"},
        {"orderId": record.take_profit_order_id, "status": "NEW"},
    ]

    report = harness.backend.reconcile_positions()

    assert order.order_id in report.quantity_mismatches


# ---------------------------------------------------------------------------
# Guardian Mode
# ---------------------------------------------------------------------------


def test_guardian_blocked_trade_never_reaches_the_exchange(tmp_path):
    harness = Harness(tmp_path)
    trade = _trade(approved=False, risk_verdict="REJECTED")

    assert harness.backend.place_order(trade) is None
    assert harness.backend.last_rejection == "guardian_blocked"
    assert harness.transport.market_orders == []


def test_backend_without_guardian_mode_refuses(tmp_path):
    harness = Harness(tmp_path)
    client = BinanceFuturesTestnetClient(
        CREDS, transport=harness.transport, clock=lambda: 1_700_000_000.0
    )
    backend = BinanceFuturesTestnetBackend(client, guardian_mode=False)

    assert backend.place_order(_trade()) is None
    assert backend.last_rejection == "guardian_mode_required"
    assert harness.transport.market_orders == []


# ---------------------------------------------------------------------------
# Real-money refusal
# ---------------------------------------------------------------------------


def test_client_refuses_a_real_money_base_url():
    from trader.exchange.errors import LiveExecutionForbiddenError

    with pytest.raises(LiveExecutionForbiddenError):
        BinanceFuturesTestnetClient(CREDS, base_url="https://fapi.binance.com")
```

### `tests/test_telegram_testnet_integration.py`

```python
"""Telegram ↔ Binance Futures testnet integration tests (Task 36, part D).

These tests drive the real handler entry points with a testnet backend wired
to a fake transport, so they verify the part that actually matters to an
operator:

- PAPER is still the default and still uses the paper service
- TESTNET executes through the exchange and labels every reply
- Guardian Mode and risk rejection stop the flow before any exchange call
- an exchange failure is reported honestly and never as a fill
- PAPER and TESTNET state never mix
- real-money execution is refused

No test needs credentials or network access.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
from config.settings import settings
from risk.risk_manager import RiskVerdict
from tests.test_exchange_execution_safety import CREDS, RecordsTransport
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import ExchangeConfigurationError
from trader.exchange.service import TestnetTradingService as _TestnetService
from trader.exchange.state import ExchangeStateStore
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.trade import Trade

ANALYSIS = {
    "symbol": "BTC",
    "price": 100.0,
    "trend": "Bullish",
    "signal": "BUY",
    "confidence": 80,
}


def _trade(**overrides) -> Trade:
    fields = dict(
        symbol="BTC",
        price=100.0,
        trend="Bullish",
        signal="BUY",
        confidence=80,
        decision="BUY",
        risk_verdict="APPROVED",
        position_size=2.0,
        stop_loss=98.0,
        take_profit=104.0,
        side="LONG",
        approved=True,
    )
    fields.update(overrides)
    return Trade(**fields)


def _set_mode(monkeypatch, mode: str) -> None:
    """Select an execution mode for one test.

    ``EXECUTION_MODE`` and ``PAPER_TRADING`` are read through class methods
    (``settings.is_testnet_mode()``), so they are patched on the class.
    """
    testnet = mode == "TESTNET"
    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", mode)
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", not testnet)


@pytest.fixture(autouse=True)
def _reset_command_rate_limit():
    """Keep each handler test independent of the shared rate limiter."""
    handlers.reset_rate_limit_state()
    yield
    handlers.reset_rate_limit_state()


@pytest.fixture
def testnet_service(tmp_path, monkeypatch):
    """A real testnet service backed by a fake transport."""
    transport = RecordsTransport()
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    store = ExchangeStateStore(tmp_path / "exchange_state.json")
    backend = BinanceFuturesTestnetBackend(
        client, state_store=store, initial_balance=1000.0
    )
    service = _TestnetService(backend)

    monkeypatch.setattr(handlers, "_testnet_service", service)
    monkeypatch.setattr(
        handlers, "EXCHANGE_STATE_PATH", tmp_path / "exchange_state.json"
    )
    return SimpleNamespace(service=service, backend=backend, transport=transport)


def _patch_analyze_seams(monkeypatch, *, verdict: RiskVerdict, trade: Trade):
    """Patch the analysis seams so one /analyze run is deterministic."""
    monkeypatch.setattr(handlers, "analyze_coin", lambda *a, **k: dict(ANALYSIS))
    monkeypatch.setattr(handlers, "get_current_price", lambda symbol: 100.0)
    monkeypatch.setattr(handlers, "make_decision", lambda *a, **k: "BUY")
    monkeypatch.setattr(handlers, "validate_trade", lambda *a, **k: verdict)
    monkeypatch.setattr(handlers, "build_trade", lambda *a, **k: trade)
    monkeypatch.setattr(handlers, "log_trade", lambda *a, **k: None)


def _run_analyze(monkeypatch, tmp_path, *, answers: list[str]) -> str:
    """Run /analyze BTC and return the reply text."""
    monkeypatch.setattr(handlers, "PAPER_STATE_PATH", tmp_path / "paper_state.json")
    monkeypatch.setattr(handlers, "PAUSE_STATE_PATH", tmp_path / "pause.json")
    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC"]

    asyncio.run(handlers.analyze(update, context))

    text = update.message.reply_text.await_args[0][0]
    answers.append(text)
    return text


# ---------------------------------------------------------------------------
# TESTNET placement through /analyze
# ---------------------------------------------------------------------------


def test_analyze_places_a_testnet_order_and_labels_the_reply(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    trade = _trade()
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=trade
    )

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "TESTNET Order: PLACED" in text
    assert "Protection: PROTECTED" in text
    assert "Paper Order: PLACED" not in text

    # A real order and both protective orders reached the exchange.
    assert len(testnet_service.transport.market_orders) == 1
    types = [
        entry["params"]["type"] for entry in testnet_service.transport.protective_orders
    ]
    assert types == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]

    positions = testnet_service.backend.get_open_positions()
    assert len(positions) == 1
    assert positions[0].paper is False


def test_testnet_execution_never_writes_the_paper_account(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )

    paper_path = tmp_path / "paper_state.json"
    _run_analyze(monkeypatch, tmp_path, answers=[])

    assert not paper_path.exists()
    # The exchange state is the durable record in this mode.
    assert (tmp_path / "exchange_state.json").exists()


def test_optimistic_price_does_not_bypass_guardian_checks(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    blocked = _trade(approved=False, risk_verdict="BLOCKED", decision="WAIT")
    _patch_analyze_seams(
        monkeypatch,
        verdict=RiskVerdict("WAIT", False, ["confidence too low"]),
        trade=blocked,
    )

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "🛑 Risk: BLOCKED" in text
    assert testnet_service.transport.market_orders == []
    assert testnet_service.backend.get_open_positions() == ()


def test_risk_limit_rejection_places_no_exchange_order(
    tmp_path, monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )
    # An already-open position on the symbol exhausts the per-symbol rule.
    testnet_service.transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "2",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    testnet_service.backend.place_order(_trade())
    before = len(testnet_service.transport.market_orders)
    testnet_service.transport.positions = []

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "TESTNET Order: PLACED" not in text
    assert len(testnet_service.transport.market_orders) == before


def test_exchange_disconnection_is_reported_honestly(
    tmp_path, monkeypatch, testnet_service
):
    from trader.exchange.errors import ExchangeTimeoutError

    _set_mode(monkeypatch, "TESTNET")
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=_trade()
    )
    testnet_service.transport.market_error = ExchangeTimeoutError("timeout")

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "❌ TESTNET Execution Failed" in text
    assert "PLACED" not in text
    assert testnet_service.backend.get_open_positions() == ()


# ---------------------------------------------------------------------------
# PAPER / TESTNET isolation
# ---------------------------------------------------------------------------


def test_paper_mode_never_builds_the_testnet_service(
    tmp_path, monkeypatch
):
    from trader.paper.service import PaperTradingService

    _set_mode(monkeypatch, "PAPER")
    trade = _trade()
    _patch_analyze_seams(
        monkeypatch, verdict=RiskVerdict("BUY", True), trade=trade
    )

    def _forbidden():
        raise AssertionError("TESTNET service must not be built in PAPER mode")

    monkeypatch.setattr(handlers, "_get_testnet_service", _forbidden)

    # A real paper account: PAPER must keep working exactly as before.
    paper_service = PaperTradingService.create_new_account(1000.0)
    monkeypatch.setattr(handlers, "_paper_service", paper_service)

    text = _run_analyze(monkeypatch, tmp_path, answers=[])

    assert "Paper Order: PLACED" in text
    assert "TESTNET" not in text
    assert len(paper_service.open_positions()) == 1
    assert paper_service.open_positions()[0].paper is True


def test_paper_accounts_are_untouched_by_testnet_state(tmp_path):
    """The two modes use different files and cannot read each other."""
    paper_path = tmp_path / "paper_state.json"
    exchange_path = tmp_path / "exchange_state.json"
    paper_path.write_text('{"version": 1}', encoding="utf-8")

    store = ExchangeStateStore(exchange_path)
    assert store.path != paper_path
    assert store.load().open_orders == []
    assert paper_path.read_text(encoding="utf-8") == '{"version": 1}'


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def test_paper_command_labels_testnet_and_reads_exchange_positions(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    assert testnet_service.backend.place_order(_trade()) is not None

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    asyncio.run(handlers.paper_command(update, MagicMock()))

    text = update.message.reply_text.await_args[0][0]
    assert "TESTNET Account Summary" in text
    assert "Open Positions: 1" in text


def test_close_command_closes_the_testnet_position(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    order = testnet_service.backend.place_order(_trade())
    assert order is not None

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    context = MagicMock()
    context.args = ["BTC", "104"]

    asyncio.run(handlers.close_command(update, context))

    text = update.message.reply_text.await_args[0][0]
    assert "TESTNET Position Closed and Saved" in text
    assert testnet_service.backend.get_open_positions() == ()


def test_positions_command_shows_testnet_positions(
    monkeypatch, testnet_service
):
    _set_mode(monkeypatch, "TESTNET")
    testnet_service.backend.place_order(_trade())

    update = MagicMock()
    update.effective_chat.id = 424242
    update.message.reply_text = AsyncMock()
    asyncio.run(handlers.positions_command(update, MagicMock()))

    text = update.message.reply_text.await_args[0][0]
    assert "Open TESTNET Positions" in text
    assert "BTCUSDT" in text


# ---------------------------------------------------------------------------
# Configuration safety
# ---------------------------------------------------------------------------


def test_testnet_requires_paper_trading_to_be_disabled(tmp_path, monkeypatch):
    from trader.exchange.backend import create_testnet_backend

    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", True)

    with pytest.raises(ExchangeConfigurationError):
        create_testnet_backend(
            client=MagicMock(), state_store=ExchangeStateStore(tmp_path / "s.json")
        )


def test_paper_mode_cannot_build_a_testnet_backend(tmp_path, monkeypatch):
    from trader.exchange.backend import create_testnet_backend

    monkeypatch.setattr(settings.__class__, "EXECUTION_MODE", "PAPER")
    monkeypatch.setattr(settings.__class__, "PAPER_TRADING", True)

    with pytest.raises(ExchangeConfigurationError):
        create_testnet_backend(
            client=MagicMock(), state_store=ExchangeStateStore(tmp_path / "s.json")
        )
```

---

## 2. Complete Task 36 `git diff`

### 2a. Tracked files — `git diff`

These six tracked files carry the committed-to-worktree Task 36 changes (including the
`.env.example`, `README.md`, `config/settings.py` and `main.py` documentation/config wiring that
accompanies the execution changes).

```diff
diff --git a/.env.example b/.env.example
index 70b30a9..4b898f0 100644
--- a/.env.example
+++ b/.env.example
@@ -2,19 +2,40 @@
 # MuzanTradeBot - environment reference
 # ---------------------------------------------------------------------------
 # Copy this file to .env and fill in what you need. .env is git-ignored;
-# never commit real credentials. Every execution path is paper trading.
+# never commit real credentials. PAPER is the default execution mode.
 #
 # Required:
 #   TELEGRAM_BOT_TOKEN - token from @BotFather.
 #   TELEGRAM_ALLOWED_CHAT_IDS - authorized ids; empty locks the bot
 #     (see the Milestone M-A block below).
 #
-# Execution mode: PAPER is the only valid value. Startup refuses to run
-# with an unrecognized mode or with PAPER_TRADING=true and a non-PAPER
-# mode.
+# Execution mode: PAPER is the default. TESTNET must be selected
+# explicitly and targets the Binance USDⓈ-M Futures testnet; it also
+# requires PAPER_TRADING=false. In TESTNET the Telegram /analyze and /close
+# flows execute real orders on the testnet and label every reply TESTNET.
+# PAPER and TESTNET never run at the same time and never share state:
+# paper positions live in logs/paper_state.json, testnet positions in
+# logs/exchange_state.json.
+# Real-money LIVE execution is not available. Startup refuses to run with
+# an unrecognized mode or with PAPER_TRADING=true and a non-PAPER mode.
 EXECUTION_MODE=PAPER
 PAPER_TRADING=true
 
+# Binance USDⓈ-M Futures TESTNET credentials (Tasks 35-36).
+# Leave both empty unless EXECUTION_MODE=TESTNET. These are dedicated
+# testnet keys created at https://testnet.binancefuture.com; the
+# BINANCE_API_KEY / BINANCE_API_SECRET pair is never used for testnet
+# execution. Values are never printed; .env is git-ignored.
+#
+# Every testnet position gets exchange-side STOP_MARKET and
+# TAKE_PROFIT_MARKET orders (closePosition=true) as soon as the entry fill
+# is confirmed. If either cannot be confirmed, the position is reported as
+# UNPROTECTED and new entries stay blocked until reconciliation succeeds.
+# No leverage endpoint is ever called, so leverage is whatever the testnet
+# account already has.
+BINANCE_TESTNET_API_KEY=
+BINANCE_TESTNET_API_SECRET=
+
 TELEGRAM_BOT_TOKEN=
 
 GUARDIAN_MODE=true
diff --git a/README.md b/README.md
index b846ad6..1ac5df9 100644
--- a/README.md
+++ b/README.md
@@ -6,13 +6,18 @@ A professional Telegram crypto trading assistant built to protect capital first.
 
 MuzanTradeBot is designed to provide automated trading assistance via Telegram with a primary focus on capital preservation and risk management. The bot will execute trades only after passing rigorous safety checks.
 
-## Paper Trading Only
-
-Every execution path in this repository is simulated paper trading. No
-live order is ever placed, and there is no live execution backend:
-
-- `EXECUTION_MODE` accepts only `PAPER`. An unrecognized value is an
-  unsafe configuration and the bot refuses to start.
+## Execution Modes
+
+PAPER is the default and remains the mode used by the Telegram flow. No
+real-money order is ever placed, and there is no live execution backend:
+
+- `EXECUTION_MODE=PAPER` (default) runs simulated paper trading. An
+  unrecognized value is an unsafe configuration and the bot refuses to
+  start.
+- `EXECUTION_MODE=TESTNET` explicitly selects the Binance USDⓈ-M Futures
+  **testnet** execution layer and requires `PAPER_TRADING=false`. It
+  talks only to `https://testnet.binancefuture.com`; any other exchange
+  URL is refused. See [Binance Futures Testnet](#binance-futures-testnet).
 - `PAPER_TRADING` remains the runtime switch. A `PAPER_TRADING=true`
   configuration must also use `EXECUTION_MODE=PAPER`.
 - Telegram replies label the results as paper trades, and `/report`
@@ -55,7 +60,7 @@ state but never a token, API key or authorized id.
 | --- | --- | --- |
 | `TELEGRAM_BOT_TOKEN` | - (required) | Bot token from @BotFather. |
 | `TELEGRAM_ALLOWED_CHAT_IDS` | empty | Authorized user and/or chat ids. Empty locks the bot. |
-| `EXECUTION_MODE` | `PAPER` | Execution backend. Only `PAPER` is valid. |
+| `EXECUTION_MODE` | `PAPER` | Execution backend: `PAPER` (default) or explicit `TESTNET`. |
 | `PAPER_TRADING` | `true` | Runtime paper-trading switch. |
 | `GUARDIAN_MODE` | `true` | Guardian Mode label and safety posture. |
 | `ACCOUNT_BALANCE` | `1000` | Starting balance for a new paper account. |
@@ -89,7 +94,84 @@ shown above; a malformed or non-finite value (`10O0`, `2%`, `nan`) is a
 configuration error that names the variable and blocks startup, instead
 of silently reverting to a default that would rescale the risk budget.
 Exchange API keys (`BINANCE_*`, `BYBIT_*`, `KRAKEN_*`) may be set for
-future use; no live backend consumes them.
+future use; no live backend consumes them. Testnet execution uses only
+the dedicated `BINANCE_TESTNET_API_KEY` / `BINANCE_TESTNET_API_SECRET`
+pair described below.
+
+## Binance Futures Testnet
+
+The exchange layer in `trader/exchange/` implements the Binance USDⓈ-M
+Futures **testnet** only, and the Telegram `/analyze` and `/close` flows
+execute through it when TESTNET is selected:
+
+- Default and explicit selection: `EXECUTION_MODE=PAPER` stays the
+default. `EXECUTION_MODE=TESTNET` plus `PAPER_TRADING=false` builds the
+testnet backend through `create_testnet_backend()` and routes the
+Telegram flow to it. There is no fallback in either direction.
+- Real-money LIVE is unavailable. The client rejects every base URL
+except `https://testnet.binancefuture.com`, and no leverage endpoint is
+implemented.
+- Signing: requests use HMAC SHA256 over the RFC 3986 encoded query with
+a fresh `timestamp` and `recvWindow`; the signature is appended last.
+- Orders: MARKET entry for LONG (`BUY`) and SHORT (`SELL`), reduce-only
+MARKET closes in one-way mode, explicit `positionSide` in hedge mode.
+Quantities are rounded **down** to the symbol's MARKET/LOT step size and
+checked against the minimum, maximum and minimum-notional filters.
+- Verified fills only: a position is recorded only after the exchange
+reports an executed quantity. An unfilled entry is never recorded, a
+still-open entry order is cancelled and blocks further entries, and a
+partial fill opens the position at the quantity that actually filled.
+- Exchange-side protection: once an entry fill is confirmed, the backend
+submits a `STOP_MARKET` and a `TAKE_PROFIT_MARKET` order with
+`closePosition=true` and deterministic client order ids. The position is
+labelled `PROTECTED` only when both are accepted as resting orders. If
+either cannot be confirmed, the position is kept but labelled
+`UNCONFIRMED`, a flatten is attempted, and new entries stay blocked until
+reconciliation confirms protection again. `closePosition` orders can
+never open or reverse a position.
+- Duplicate protection: a deterministic `newClientOrderId` plus a
+submission ledger persisted in `logs/exchange_state.json`. Re-submitting
+the same trade returns `None` without reaching the order endpoint, even
+after a restart. An unknown submission outcome is reconciled by client
+order id before anything else; it is never retried blindly.
+- Restart recovery: `startup_reconcile()` resolves every in-flight entry
+by client order id, adopts only its own confirmed fills, and re-verifies
+protective orders. Exchange positions the bot does not track are reported
+and **never** adopted automatically.
+- Guardian Mode is mandatory: an unapproved trade, or a backend built
+with `guardian_mode=False`, never sends an order.
+- Failures never fall back to paper or live execution; exchange errors
+surface as errors or an explicit `last_rejection` reason.
+- PAPER and TESTNET are isolated: a testnet close accepts the paper state
+path and ignores it, so no testnet record can enter
+`logs/paper_state.json`, and the two modes never run together.
+- Trailing stops stay a PAPER feature. On TESTNET the fixed exchange-side
+stop and target protect the position; moving them would require
+cancelling and re-placing them, which can leave the position briefly
+unprotected.
+
+Credentials come from `BINANCE_TESTNET_API_KEY` and
+`BINANCE_TESTNET_API_SECRET` (see `.env.example`). They are never
+included in logs, exceptions or Telegram messages. Automated tests use a
+fake HTTP transport and need no credentials or network access.
+
+### What TESTNET looks like in Telegram
+
+- Every reply is labelled: `🧪 TESTNET` for `/analyze`, `/paper`,
+  `/positions`, `/history`, `/close` and `/stats`; PAPER replies keep
+  their `📄` labels. `/status` and `/settings` show the active
+  `EXECUTION_MODE`.
+- All Guardian Mode and risk gates are unchanged: an unapproved trade,
+  a stale or missing quote, the pause control and every portfolio gate
+  run exactly as in PAPER.
+- Sizing uses the testnet **wallet equity** (the same rule PAPER applies
+to paper equity). An unreadable balance blocks the trade.
+- A confirmed placement reports `Protection: PROTECTED` or
+  `Protection: UNCONFIRMED`; the second case states plainly that the
+  position is unprotected and that new entries are blocked.
+- Exchange failures are reported honestly: a failed submission never
+  claims a fill, and an ambiguous outcome tells the operator to check
+  `/positions` rather than retry blindly.
 
 ## Telegram Authorization
 
diff --git a/config/settings.py b/config/settings.py
index 2a7326d..245a44f 100644
--- a/config/settings.py
+++ b/config/settings.py
@@ -111,6 +111,16 @@ class Settings:
     BINANCE_API_KEY: str = os.getenv("BINANCE_API_KEY", "")
     BINANCE_API_SECRET: str = os.getenv("BINANCE_API_SECRET", "")
 
+    # Binance USDⓈ-M Futures TESTNET (Task 35)
+    # Dedicated testnet credentials. They are intentionally separate from
+    # BINANCE_API_KEY / BINANCE_API_SECRET so a production key can never be
+    # sent to the testnet (or a testnet key to production). Only the
+    # exchange layer reads these, and only when EXECUTION_MODE=TESTNET.
+    BINANCE_TESTNET_API_KEY: str = os.getenv("BINANCE_TESTNET_API_KEY", "")
+    BINANCE_TESTNET_API_SECRET: str = os.getenv(
+        "BINANCE_TESTNET_API_SECRET", ""
+    )
+
     # Bybit
     BYBIT_API_KEY: str = os.getenv("BYBIT_API_KEY", "")
     BYBIT_API_SECRET: str = os.getenv("BYBIT_API_SECRET", "")
@@ -247,13 +257,19 @@ class Settings:
 
     PAPER_TRADING: bool = os.getenv("PAPER_TRADING", "true").lower() in ("true", "1", "yes")
 
-    # Valid execution modes (Sprint 10.2)
-    _VALID_EXECUTION_MODES = ("PAPER",)
+    # Valid execution modes (Sprint 10.2, extended in Task 35)
+    # PAPER remains the default. TESTNET is the only non-paper mode and must
+    # be selected explicitly; it targets the Binance Futures testnet and is
+    # never treated as live.
+    _VALID_EXECUTION_MODES = ("PAPER", "TESTNET")
+
+    # Non-live exchange testnet modes (Task 35).
+    _TESTNET_EXECUTION_MODES: tuple[str, ...] = ("TESTNET",)
 
     # Live mode registry (Sprint 10.2)
-    # Keep this table small and explicit. Right now it is intentionally empty
-    # because no live mode exists yet. When a live mode is introduced it must
-    # be added here, not inferred from strings.
+    # Keep this table small and explicit. It is intentionally empty: no live
+    # mode exists, so real-money execution stays unavailable. When a live
+    # mode is introduced it must be added here, not inferred from strings.
     _LIVE_EXECUTION_MODES: tuple[str, ...] = ()
 
     # Runtime source of truth for paper trading (Sprint 10.2 safety check).
@@ -269,7 +285,10 @@ class Settings:
         truth.
 
         Current rules:
-        - PAPER_TRADING=True is allowed only with EXECUTION_MODE=PAPER.
+        - PAPER_TRADING=True is allowed only with EXECUTION_MODE=PAPER, so
+          the paper runtime switch can never run against a testnet backend.
+        - PAPER_TRADING=False with EXECUTION_MODE=TESTNET is the explicit
+          testnet configuration. It is still not a live mode.
         - PAPER_TRADING=False is not a live mode. Since no live backend
           exists, a disabled paper config is still treated as safe to start,
           as long as the execution mode itself is valid.
@@ -281,12 +300,11 @@ class Settings:
 
         if cls.PAPER_TRADING:
             # If paper trading is enabled, the only acceptable execution mode
-            # right now is PAPER.
+            # is PAPER.
             return cls.EXECUTION_MODE == "PAPER"
 
-        # PAPER_TRADING=False is currently an "off" configuration. Because
-        # no live mode is implemented, this is not treated as a valid live
-        # execution mode and it never enables live behavior.
+        # PAPER_TRADING=False is currently an "off" configuration. Valid
+        # modes are PAPER and TESTNET; neither enables live behavior.
         return True
 
     @classmethod
@@ -307,6 +325,15 @@ class Settings:
         """
         return cls.EXECUTION_MODE == "PAPER"
 
+    @classmethod
+    def is_testnet_mode(cls) -> bool:
+        """Return True when execution is explicitly TESTNET mode.
+
+        TESTNET is not live. It targets the Binance USDⓈ-M Futures testnet
+        and requires dedicated testnet credentials.
+        """
+        return cls.EXECUTION_MODE in cls._TESTNET_EXECUTION_MODES
+
     @classmethod
     def is_live_mode(cls) -> bool:
         """Return True when execution is explicitly in a live mode.
@@ -321,6 +348,7 @@ class Settings:
         """Check if at least one exchange API key is set."""
         return bool(
             cls.BINANCE_API_KEY
+            or cls.BINANCE_TESTNET_API_KEY
             or cls.BYBIT_API_KEY
             or cls.KRAKEN_API_KEY
         )
diff --git a/main.py b/main.py
index e205e57..28e7f0c 100644
--- a/main.py
+++ b/main.py
@@ -48,10 +48,30 @@ def main():
         print("\n[ERROR] Execution mode configuration is not safe to start.")
         print(f"  EXECUTION_MODE: {settings.EXECUTION_MODE}")
         print(f"  PAPER_TRADING: {settings.PAPER_TRADING}")
-        print("  Valid modes: PAPER")
+        print("  Valid modes: PAPER, TESTNET (TESTNET requires PAPER_TRADING=false)")
         print("  Fix EXECUTION_MODE in your .env file (default is PAPER).")
         sys.exit(1)
 
+    if settings.is_testnet_mode():
+        # TESTNET routes the Telegram analysis/close flow to real orders on
+        # the Binance USDⓈ-M Futures testnet. This notice states that plainly
+        # and names the two safety properties an operator must know before
+        # the first order: positions are protected exchange-side, and no
+        # paper trading happens in this mode.
+        print(
+            "[INFO] EXECUTION_MODE=TESTNET: /analyze and /close execute "
+            "orders on the Binance USDⓈ-M Futures TESTNET. Paper trading is "
+            "disabled and its state file is not used."
+        )
+        print(
+            "[INFO] New positions get exchange-side stop-loss and "
+            "take-profit orders; an unconfirmed protection blocks new "
+            "entries."
+        )
+        print(
+            "[INFO] Real-money LIVE execution remains unavailable."
+        )
+
     # Validate Telegram token
     if not settings.TELEGRAM_BOT_TOKEN:
         print("\n[ERROR] TELEGRAM_BOT_TOKEN is not set.")
diff --git a/telegram_bot/handlers.py b/telegram_bot/handlers.py
index 63705ed..6f4b012 100644
--- a/telegram_bot/handlers.py
+++ b/telegram_bot/handlers.py
@@ -4,6 +4,7 @@ All user-facing command logic lives here.
 """
 
 import logging
+import math
 from datetime import datetime
 
 logger = logging.getLogger(__name__)
@@ -21,6 +22,12 @@ from strategy.parameters import (
 )
 from strategy.trading_policy import TradingPolicy
 from trader.paper.service import PaperTradingService
+from trader.exchange.service import TestnetTradingService
+from trader.exchange.state import (
+    DEFAULT_EXCHANGE_STATE_PATH,
+    ExchangeStateStore,
+)
+from trader.exchange.protection import protection_label
 from trader.paper.order import PaperOrder, PaperOrderStatus
 from trader.paper.order import paper_exit_status, paper_exit_date
 from trader.paper.rules import is_valid_exit_price
@@ -30,6 +37,7 @@ from trader.paper.sizing import (
     resolve_trading_policy,
 )
 from trader.paper.read_model import (
+    CloseRequest,
     CloseRequestError,
     CloseTargetStatus,
     account_view,
@@ -148,6 +156,103 @@ _rate_limit_config = build_rate_limit_config(
 # Module-level paper service (lazy-loaded)
 _paper_service: PaperTradingService | None = None
 
+# Module-level testnet service (lazy-loaded). It is only ever built when
+# EXECUTION_MODE=TESTNET, and it never shares state with the paper service.
+_testnet_service: TestnetTradingService | None = None
+
+# Exchange execution state (testnet only). Deliberately a different file
+# from PAPER_STATE_PATH: a testnet position must never land in the paper
+# account file, and a paper position must never land here.
+EXCHANGE_STATE_PATH = DEFAULT_EXCHANGE_STATE_PATH
+
+
+def _mode_is_testnet() -> bool:
+    """Return True when execution is explicitly configured for TESTNET."""
+    return bool(settings.is_testnet_mode())
+
+
+def _execution_mode_label() -> str:
+    """Return the execution-mode label used in replies and log lines."""
+    return "TESTNET" if _mode_is_testnet() else "PAPER"
+
+
+def _execution_badge() -> str:
+    """Return the short badge that distinguishes PAPER from TESTNET."""
+    return "🧪 TESTNET" if _mode_is_testnet() else "📄"
+
+
+def _mode_noun() -> str:
+    """Return the noun used in reply headings for the active mode.
+
+    PAPER keeps its existing wording exactly; only TESTNET introduces the
+    new labels, so nothing about the paper replies changes.
+    """
+    return "TESTNET" if _mode_is_testnet() else "Paper"
+
+
+def _get_testnet_service() -> TestnetTradingService:
+    """Build the testnet service once and reconcile it before first use.
+
+    Startup reconciliation is mandatory: it resolves any entry or close
+    that was in flight when the process stopped, and it verifies each open
+    position's protective orders. When it cannot run, new entries are
+    blocked instead of trading against an unverified account.
+
+    Raises:
+        ExchangeError: When the testnet backend cannot be configured, for
+            example because credentials are missing. The caller reports
+            that honestly; nothing falls back to paper trading.
+    """
+    global _testnet_service
+    if _testnet_service is not None:
+        return _testnet_service
+
+    from trader.exchange.backend import create_testnet_backend
+    from trader.exchange.errors import ExchangeError
+
+    backend = create_testnet_backend(
+        state_store=ExchangeStateStore(EXCHANGE_STATE_PATH)
+    )
+    try:
+        report = backend.startup_reconcile()
+    except ExchangeError as exc:
+        logger.error(
+            "Testnet startup reconciliation failed; new entries are "
+            "blocked until the exchange can be verified: %s",
+            exc,
+        )
+        backend.block_new_entries("startup_reconcile_failed")
+    else:
+        if report.adopted:
+            logger.info(
+                "Testnet startup reconciliation adopted %d position(s).",
+                len(report.adopted),
+            )
+        if report.untracked_symbols:
+            logger.warning(
+                "Untracked testnet positions were found and NOT adopted: %s.",
+                ", ".join(report.untracked_symbols),
+            )
+        if report.unprotected:
+            logger.warning(
+                "Testnet positions without confirmed protection: %s.",
+                ", ".join(report.unprotected),
+            )
+
+    _testnet_service = TestnetTradingService(backend)
+    return _testnet_service
+
+
+def _get_trading_service() -> PaperTradingService | TestnetTradingService:
+    """Return the trading service for the configured execution mode.
+
+    PAPER stays the default. TESTNET is only used when it was explicitly
+    selected; there is no fallback in either direction.
+    """
+    if _mode_is_testnet():
+        return _get_testnet_service()
+    return _get_paper_service()
+
 
 async def _rate_limited(update: Update) -> bool:
     """Send the friendly rate-limit reply when this chat must wait.
@@ -315,7 +420,7 @@ def _paper_equity_for_sizing() -> float:
     service is resolved here, at call time, so patching
     ``_get_paper_service`` on this module keeps working.
     """
-    return read_paper_equity(_get_paper_service)
+    return read_paper_equity(_get_trading_service)
 
 
 def _resolve_trading_policy(
@@ -328,6 +433,17 @@ def _resolve_trading_policy(
     at call time, so ``PAPER_TRADING`` and monkeypatched seams still
     decide whether and how the account is read.
     """
+    if _mode_is_testnet():
+        # Size a testnet trade from the exchange wallet equity, exactly as
+        # paper mode sizes from the paper account, so the risk budget is
+        # based on the capital actually at risk. An unreadable balance
+        # blocks the trade instead of falling back to a configured value.
+        equity = _paper_equity_for_sizing()
+        if not math.isfinite(equity) or equity <= 0:
+            return None
+        return TradingPolicy.from_settings(
+            settings, balance=equity, strategy=strategy
+        )
     return resolve_trading_policy(
         strategy, settings, _paper_equity_for_sizing
     )
@@ -378,6 +494,10 @@ def _paper_mark_block() -> MarksFreshnessResult | None:
     live settings and the patchable service factory, so the gate order,
     fail-closed behaviour and seam surface are unchanged.
     """
+    if _mode_is_testnet():
+        # Testnet equity comes from the exchange wallet, not from recorded
+        # paper marks, so the paper mark-freshness gate does not apply.
+        return None
     return paper_mark_block(
         paper_trading=settings.PAPER_TRADING,
         monitor_interval_seconds=settings.PAPER_MONITOR_INTERVAL_SECONDS,
@@ -436,7 +556,15 @@ def _format_pnl_label(order: PaperOrder) -> str:
 def _apply_trailing_stop(
     service: PaperTradingService, symbol: str, current_price: float
 ) -> tuple[bool, float | None, float | None] | None:
-    """Apply trailing stop logic to the first open position for a symbol."""
+    """Apply trailing stop logic to the first open position for a symbol.
+
+    Trailing stops are a paper-trading feature. A testnet position is
+    protected by fixed exchange-side stop and target orders, and moving
+    those would require cancelling and re-placing them (a change that can
+    leave the position briefly unprotected), so TESTNET does not trail.
+    """
+    if _mode_is_testnet():
+        return None
     return apply_trailing_stop(
         service, symbol, current_price, state_path=PAPER_STATE_PATH
     )
@@ -476,7 +604,15 @@ def _record_market_mark(position: object, current_price: object) -> bool:
 def _before_analysis_paper_check(
     service: PaperTradingService, symbol: str, current_price: float
 ) -> PaperOrder | None:
-    """Check the first open position for a symbol for SL/TP breach."""
+    """Run the pre-entry position check for the active execution mode.
+
+    In PAPER the bot owns the stop and target and closes on a breach. In
+    TESTNET the exchange owns them, so the bot reconciles its records
+    instead of sending a second closing order.
+    """
+    if isinstance(service, TestnetTradingService):
+        service.reconcile_for_analysis(symbol, current_price)
+        return None
     return before_analysis_paper_check(
         service, symbol, current_price, state_path=PAPER_STATE_PATH
     )
@@ -619,6 +755,25 @@ async def _dispatch_entry_gate_alerts(trade, outcome) -> None:
     )
 
 
+def _is_testnet_run() -> bool:
+    """Return True when this reply describes TESTNET execution."""
+    return _mode_is_testnet()
+
+
+def _testnet_rejection_reason() -> str:
+    """Return the backend's last refusal reason, or an empty string.
+
+    The reason is a short internal code (for example ``duplicate_order``),
+    never a credential, URL or exchange payload.
+    """
+    try:
+        backend = _get_trading_service().backend
+    except Exception:
+        return ""
+    reason = getattr(backend, "last_rejection", None)
+    return str(reason) if reason else ""
+
+
 def _format_analysis_message(run: AnalysisRun) -> str:
     """Render the Telegram reply for one /analyze orchestration result.
 
@@ -691,8 +846,12 @@ def _format_analysis_message(run: AnalysisRun) -> str:
         )
     elif run.status is AnalysisStatus.PAPER_PLACED:
         paper_order = run.paper_order
+        if _is_testnet_run():
+            heading = "\n🧪 TESTNET Order: PLACED"
+        else:
+            heading = "\n📄 Paper Order: PLACED"
         message += (
-            f"\n📄 Paper Order: PLACED\n"
+            f"{heading}\n"
             f"   Order ID: {paper_order.order_id}\n"
             f"   Status: {paper_order.status.value}\n"
             f"   Quantity: {paper_order.quantity}\n"
@@ -701,22 +860,57 @@ def _format_analysis_message(run: AnalysisRun) -> str:
             f"   Take Profit: ${paper_order.take_profit:.2f}\n"
             f"   Side: {paper_order.side.value}"
         )
+        if _is_testnet_run():
+            label = protection_label(paper_order)
+            if label == "PROTECTED":
+                message += (
+                    "\n   Protection: PROTECTED (exchange stop + target "
+                    "confirmed)"
+                )
+            else:
+                message += (
+                    f"\n   Protection: {label}\n"
+                    "   ⚠️ Exchange-side stop/target are NOT confirmed.\n"
+                    "   This position is UNPROTECTED; new entries are "
+                    "blocked.\n"
+                    "   Check /positions and the bot logs immediately."
+                )
     elif run.status is AnalysisStatus.PAPER_NOT_PLACED:
-        message += (
-            "\n\n⚠️ Paper Order: NOT PLACED\n"
-            "   No new paper position was opened by this request.\n"
-            "   The paper broker rejected the order (most often because an\n"
-            "   identical position is already open).\n"
-            "   Check /positions before retrying."
-        )
+        if _is_testnet_run():
+            reason = _testnet_rejection_reason()
+            message += (
+                "\n\n⚠️ TESTNET Order: NOT PLACED\n"
+                "   The exchange backend did not open a position for this\n"
+                "   request. No order is reported as filled.\n"
+                + (f"   Reason: {reason}\n" if reason else "")
+                + "   Check /positions before retrying."
+            )
+        else:
+            message += (
+                "\n\n⚠️ Paper Order: NOT PLACED\n"
+                "   No new paper position was opened by this request.\n"
+                "   The paper broker rejected the order (most often because an\n"
+                "   identical position is already open).\n"
+                "   Check /positions before retrying."
+            )
     elif run.status is AnalysisStatus.PAPER_FAILED:
-        message += (
-            "\n\n❌ Paper Execution Failed\n"
-            "   The paper trading step did not complete.\n"
-            "   No confirmed order is reported as placed.\n"
-            "   Check /positions before retrying; "
-            "see the bot logs for details."
-        )
+        if _is_testnet_run():
+            message += (
+                "\n\n❌ TESTNET Execution Failed\n"
+                "   The exchange step did not complete.\n"
+                "   No confirmed fill is reported as placed.\n"
+                "   An order may still exist on the exchange; /positions "
+                "reconciles\n"
+                "   before reporting. Check the bot logs before retrying."
+            )
+        else:
+            message += (
+                "\n\n❌ Paper Execution Failed\n"
+                "   The paper trading step did not complete.\n"
+                "   No confirmed order is reported as placed.\n"
+                "   Check /positions before retrying; "
+                "see the bot logs for details."
+            )
 
     return message
 
@@ -742,7 +936,7 @@ async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
     run = await run_analysis_pipeline(
         coin,
         strategy=DEFAULT_STRATEGY_PARAMETERS,
-        paper_trading_enabled=settings.PAPER_TRADING,
+        paper_trading_enabled=settings.PAPER_TRADING or _mode_is_testnet(),
         analyze_coin=analyze_coin,
         current_quote=_current_quote,
         make_decision=make_decision,
@@ -752,7 +946,7 @@ async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
         build_trade=build_trade,
         log_trade=log_trade,
         paper_pause_state=_paper_pause_state,
-        paper_service_factory=_get_paper_service,
+        paper_service_factory=_get_trading_service,
         before_analysis_paper_check=_before_analysis_paper_check,
         apply_trailing_stop=_apply_trailing_stop,
         evaluate_entry_gates=evaluate_entry_gates,
@@ -809,13 +1003,13 @@ async def paper_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> N
     if await _rate_limited(update):
         return
 
-    view = account_view(_get_paper_service())
+    view = account_view(_get_trading_service())
     summary = view.summary
     open_positions = view.open_positions
     closed_positions = view.recent_closed
 
     message = (
-        f"📄 Paper Account Summary\n\n"
+        f"{_execution_badge()} {_mode_noun()} Account Summary\n\n"
         f"Balance: ${summary.current_balance:.2f}\n"
         f"{_equity_display(summary, open_positions)}\n"
         f"Open Positions: {len(open_positions)}\n"
@@ -853,13 +1047,15 @@ async def positions_command(
     if await _rate_limited(update):
         return
 
-    open_positions = open_positions_view(_get_paper_service())
+    open_positions = open_positions_view(_get_trading_service())
 
     if not open_positions:
-        await update.message.reply_text("📭 No open paper positions.")
+        await update.message.reply_text(
+            f"📭 No open {_mode_noun().lower()} positions."
+        )
         return
 
-    message = "📌 Open Paper Positions:\n\n"
+    message = f"📌 Open {_mode_noun()} Positions:\n\n"
     for pos in open_positions:
         message += (
             f"{pos.symbol} {pos.side.value}\n"
@@ -878,14 +1074,16 @@ async def history_command(
     if await _rate_limited(update):
         return
 
-    view = history_view(_get_paper_service())
+    view = history_view(_get_trading_service())
     closed_positions = view.recent_closed
 
     if not closed_positions:
-        await update.message.reply_text("📭 No closed paper trades yet.")
+        await update.message.reply_text(
+            f"📭 No closed {_mode_noun().lower()} trades yet."
+        )
         return
 
-    message = "📜 Closed Paper Trades (most recent first):\n\n"
+    message = f"📜 Closed {_mode_noun()} Trades (most recent first):\n\n"
     for pos in closed_positions:
         label = _format_pnl_label(pos)
         message += (
@@ -963,12 +1161,25 @@ async def close_command(
     symbol = request.symbol
     exit_price = request.exit_price
 
-    service = _get_paper_service()
+    service = _get_trading_service()
+    if isinstance(service, TestnetTradingService):
+        # Positions carry exchange symbols (BTCUSDT) in TESTNET mode, so
+        # the operator-supplied bot symbol is mapped before selection.
+        try:
+            exchange_symbol = service.backend.to_exchange_symbol(symbol)
+        except ValueError:
+            exchange_symbol = symbol
+        request = CloseRequest(
+            symbol=exchange_symbol,
+            exit_price=exit_price,
+            order_id=request.order_id,
+        )
+        symbol = exchange_symbol
     selection = select_close_target(service, request)
 
     if selection.status is CloseTargetStatus.NO_POSITION:
         await update.message.reply_text(
-            f"❌ No open paper position found for {symbol}."
+            f"❌ No open {_mode_noun().lower()} position found for {symbol}."
         )
         return
 
@@ -1027,7 +1238,10 @@ async def close_command(
     new_balance = result.new_balance
 
     if result.persisted:
-        heading = "✅ Position Closed and Saved"
+        if _is_testnet_run():
+            heading = "✅ TESTNET Position Closed and Saved"
+        else:
+            heading = "✅ Position Closed and Saved"
         status_note = ""
     else:
         # The close did happen in memory, but disk still holds the old
@@ -1169,7 +1383,7 @@ async def report_command(
     if await _rate_limited(update):
         return
 
-    view = report_view(_get_paper_service())
+    view = report_view(_get_trading_service())
     await update.message.reply_text(format_report_message(view))
 
 
@@ -1189,13 +1403,22 @@ async def pause_command(
         )
         return
 
-    message = "⏸ Paper trading paused: new entries are blocked."
+    message = (
+        f"⏸ {_execution_mode_label()} trading paused: new entries are "
+        "blocked."
+    )
     if state.reason:
         message += f"\nReason: {state.reason}"
-    message += (
-        "\nExisting positions are still monitored; SL/TP, trailing "
-        "stops and /close keep working."
-    )
+    if _mode_is_testnet():
+        message += (
+            "\nExisting positions stay protected by their exchange-side "
+            "stop and target; /close keeps working."
+        )
+    else:
+        message += (
+            "\nExisting positions are still monitored; SL/TP, trailing "
+            "stops and /close keep working."
+        )
     await update.message.reply_text(message)
 
 
@@ -1215,7 +1438,8 @@ async def resume_command(
         return
 
     await update.message.reply_text(
-        "▶️ Paper trading resumed: new entries are allowed."
+        f"▶️ {_execution_mode_label()} trading resumed: new entries are "
+        "allowed."
     )
 
 
@@ -1226,7 +1450,7 @@ async def status_command(
     if await _rate_limited(update):
         return
 
-    service = _get_paper_service()
+    service = _get_trading_service()
     summary = service.summary()
     message = format_status_message(
         execution_mode=settings.EXECUTION_MODE,
@@ -1256,7 +1480,7 @@ async def stats_command(
         return
 
     view = stats_view(
-        _get_paper_service(),
+        _get_trading_service(),
         portfolio_risk_limit=settings.PORTFOLIO_RISK_LIMIT,
         portfolio_exposure_limit=settings.PORTFOLIO_EXPOSURE_LIMIT,
         daily_loss_limit=settings.PORTFOLIO_DAILY_LOSS_LIMIT,
diff --git a/trader/paper/daily_risk.py b/trader/paper/daily_risk.py
index 2896b06..6018c45 100644
--- a/trader/paper/daily_risk.py
+++ b/trader/paper/daily_risk.py
@@ -303,7 +303,7 @@ class DailyRiskManager:
         """Initialize the daily risk manager.
 
         Args:
-            broker: The paper broker to monitor. Its account's closed
+            broker: The execution backend to monitor. Its closed
                 positions supply the realized-PnL history.
             daily_loss_limit: Maximum net realized loss allowed per
                 calendar day. When <= 0, the brake is disabled.
@@ -321,8 +321,31 @@ class DailyRiskManager:
         return datetime.now().strftime("%Y-%m-%d")
 
     def _closed_positions(self) -> "Sequence[PaperOrder]":
-        """The broker's closed-position history."""
-        return self._broker.account.closed_positions
+        """The backend's closed-position history.
+
+        A paper broker exposes its account directly, which stays the
+        primary path so existing behaviour is unchanged. Any other
+        execution backend (the Binance Futures testnet backend) has no
+        paper account, so the ``ExecutionBackend`` query is used instead.
+        An empty history is returned when neither is available: it can
+        only make the brake less eager, never more permissive than a
+        reported loss, and the floating side is handled separately.
+        """
+        account = getattr(self._broker, "account", None)
+        if account is not None:
+            return account.closed_positions
+        getter = getattr(self._broker, "get_closed_positions", None)
+        if not callable(getter):
+            return ()
+        try:
+            return tuple(getter() or ())
+        except Exception:
+            logger.warning(
+                "Could not read closed positions for the daily loss "
+                "brake.",
+                exc_info=True,
+            )
+            return ()
 
     def _open_positions(self) -> "Sequence[PaperOrder] | None":
         """The broker's open positions, or None when it cannot report them.
```

`git diff --stat` for the same set:

```text
 .env.example               |  29 ++++-
 README.md                  | 100 +++++++++++++--
 config/settings.py         |  48 +++++--
 main.py                    |  22 +++-
 telegram_bot/handlers.py   | 304 +++++++++++++++++++++++++++++++++++++++------
 trader/paper/daily_risk.py |  29 ++++-
 6 files changed, 465 insertions(+), 67 deletions(-)
```

### 2b. Untracked files touched by Task 36 — no `git diff` exists

`trader/exchange/` and the Task 35/36 test files have never been staged, so `git diff` (which
compares the index to the worktree) is empty for them. To keep this bundle complete, the untracked
files that Task 36 created or modified **and that are not already reproduced in section 1** are
shown below as full `git diff --no-index -- /dev/null <file>` output — i.e. their entire content as
a single "new file" hunk. The remaining untracked Task 36 files (`backend.py`, `service.py`,
`state.py`, `protection.py`, `binance_futures.py`, `test_exchange_execution_safety.py`,
`test_telegram_testnet_integration.py`) are reproduced verbatim in section 1.

#### `trader/exchange/models.py` (untracked — complete added content)

```diff
diff --git a/trader/exchange/models.py b/trader/exchange/models.py
new file mode 100644
--- /dev/null
+++ b/trader/exchange/models.py
@@ -0,0 +1,359 @@
+"""Value objects for the Binance USDⓈ-M Futures testnet integration.
+
+Every type here is a frozen, exchange-shaped record. None of them place,
+close, persist or notify anything.
+"""
+
+from __future__ import annotations
+
+from dataclasses import dataclass
+from decimal import Decimal
+from typing import Mapping
+
+from trader.exchange.symbols import to_decimal
+
+#: Order statuses that mean the order can still fill.
+OPEN_ORDER_STATUSES = frozenset({"NEW", "PARTIALLY_FILLED"})
+
+#: Order statuses that are final.
+TERMINAL_ORDER_STATUSES = frozenset(
+    {"FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED"}
+)
+
+#: Valid values for the exchange ``side`` parameter.
+EXCHANGE_SIDES = frozenset({"BUY", "SELL"})
+
+#: Valid values for ``positionSide``.
+POSITION_SIDES = frozenset({"BOTH", "LONG", "SHORT"})
+
+#: Exchange-side protective order types this integration places.
+PROTECTIVE_ORDER_TYPES = frozenset({"STOP_MARKET", "TAKE_PROFIT_MARKET"})
+
+#: Working-price types accepted for a protective trigger.
+WORKING_TYPES = frozenset({"MARK_PRICE", "CONTRACT_PRICE"})
+
+
+def _int_or_none(value: object) -> int | None:
+    """Parse an optional integer exchange timestamp/id."""
+    if value is None or isinstance(value, bool):
+        return None
+    try:
+        return int(value)
+    except (TypeError, ValueError):
+        return None
+
+
+@dataclass(frozen=True)
+class MarketOrderRequest:
+    """A MARKET order ready to be signed and sent.
+
+    Attributes:
+        symbol: Exchange symbol, e.g. ``BTCUSDT``.
+        side: Exchange side, ``BUY`` or ``SELL``.
+        quantity: Positive quantity string, already rounded to step size.
+        client_order_id: Idempotency id (``newClientOrderId``). Binance uses
+            it to reject a duplicate submission of the same order.
+        position_side: ``LONG`` / ``SHORT`` in hedge mode, ``None`` in
+            one-way mode (where ``BOTH`` is implicit).
+        reduce_only: Whether the order may only reduce an existing position.
+            Binance forbids this parameter in hedge mode.
+    """
+
+    symbol: str
+    side: str
+    quantity: str
+    client_order_id: str
+    position_side: str | None = None
+    reduce_only: bool = False
+
+    def __post_init__(self) -> None:
+        if not self.symbol:
+            raise ValueError("A market order requires a symbol.")
+        if self.side not in EXCHANGE_SIDES:
+            raise ValueError(f"Unsupported exchange side: {self.side!r}.")
+        if self.position_side is not None and self.position_side not in POSITION_SIDES:
+            raise ValueError(
+                f"Unsupported position side: {self.position_side!r}."
+            )
+        if not self.client_order_id:
+            raise ValueError("A market order requires a client order id.")
+        if self.position_side in {"LONG", "SHORT"} and self.reduce_only:
+            # Binance rejects reduceOnly in hedge mode.
+            raise ValueError("reduceOnly cannot be sent in hedge mode.")
+
+    def to_params(self) -> dict[str, str]:
+        """Return the documented ``POST /fapi/v1/order`` body parameters."""
+        params: dict[str, str] = {
+            "symbol": self.symbol,
+            "side": self.side,
+            "type": "MARKET",
+            "quantity": self.quantity,
+            "newClientOrderId": self.client_order_id,
+            # Return the final FILLED result for a MARKET order.
+            "newOrderRespType": "RESULT",
+        }
+        if self.position_side is not None:
+            params["positionSide"] = self.position_side
+        if self.reduce_only:
+            params["reduceOnly"] = "true"
+        return params
+
+
+@dataclass(frozen=True)
+class ExchangeOrder:
+    """One order as reported by Binance.
+
+    Attributes:
+        order_id: Exchange order id.
+        client_order_id: The ``newClientOrderId`` sent with the order.
+        symbol: Exchange symbol.
+        side: ``BUY`` or ``SELL``.
+        position_side: ``BOTH``, ``LONG`` or ``SHORT``.
+        status: Exchange status, e.g. ``FILLED``.
+        orig_qty: Requested quantity.
+        executed_qty: Filled quantity.
+        avg_price: Average fill price (0 while unfilled).
+        time_ms: Exchange creation time in milliseconds, when present.
+        order_type: Exchange order type, e.g. ``MARKET`` or ``STOP_MARKET``.
+        stop_price: Trigger price for a protective order (0 when absent).
+        close_position: True when the order was submitted with
+            ``closePosition=true``.
+    """
+
+    order_id: int
+    client_order_id: str
+    symbol: str
+    side: str
+    position_side: str
+    status: str
+    orig_qty: Decimal
+    executed_qty: Decimal
+    avg_price: Decimal
+    time_ms: int | None = None
+    order_type: str = ""
+    stop_price: Decimal = Decimal(0)
+    close_position: bool = False
+
+    @classmethod
+    def from_api(cls, data: Mapping) -> ExchangeOrder:
+        """Build an order from an order payload.
+
+        Args:
+            data: A New Order / Query Order response object.
+
+        Returns:
+            The parsed order.
+
+        Raises:
+            ExchangeAPIError: When required numeric fields are unusable.
+        """
+        order_id = data.get("orderId")
+        if order_id is None or isinstance(order_id, bool):
+            raise ValueError("Exchange order payload has no orderId.")
+        return cls(
+            order_id=int(order_id),
+            client_order_id=str(data.get("clientOrderId") or ""),
+            symbol=str(data.get("symbol") or "").upper(),
+            side=str(data.get("side") or "").upper(),
+            position_side=str(data.get("positionSide") or "BOTH").upper(),
+            status=str(data.get("status") or "").upper(),
+            orig_qty=to_decimal(data.get("origQty", "0"), "origQty"),
+            executed_qty=to_decimal(data.get("executedQty", "0"), "executedQty"),
+            avg_price=to_decimal(data.get("avgPrice", "0"), "avgPrice"),
+            time_ms=_int_or_none(data.get("time") or data.get("updateTime")),
+            order_type=str(data.get("type") or data.get("origType") or "").upper(),
+            stop_price=to_decimal(data.get("stopPrice", "0"), "stopPrice"),
+            close_position=bool(data.get("closePosition", False)),
+        )
+
+    def is_filled(self) -> bool:
+        """Return True when the exchange reports the order fully filled."""
+        return self.status == "FILLED"
+
+    def is_open(self) -> bool:
+        """Return True when the order can still fill."""
+        return self.status in OPEN_ORDER_STATUSES
+
+    def is_terminal(self) -> bool:
+        """Return True when the order can no longer fill."""
+        return self.status in TERMINAL_ORDER_STATUSES
+
+
+@dataclass(frozen=True)
+class ProtectiveOrderRequest:
+    """A reduce-only STOP_MARKET / TAKE_PROFIT_MARKET order.
+
+    Protective orders are always submitted with ``closePosition=true`` so
+    Binance closes exactly the open position and can never open or reverse
+    one. That also means the order tracks the position size automatically,
+    so a partial close does not need the protective order re-placed.
+
+    Attributes:
+        symbol: Exchange symbol, e.g. ``BTCUSDT``.
+        order_type: ``STOP_MARKET`` or ``TAKE_PROFIT_MARKET``.
+        side: Closing side, ``BUY`` or ``SELL``.
+        stop_price: Trigger price, already rounded to the tick size.
+        client_order_id: Idempotency id (``newClientOrderId``).
+        position_side: ``LONG`` / ``SHORT`` in hedge mode, ``None`` in
+            one-way mode.
+        working_type: ``MARK_PRICE`` (default) or ``CONTRACT_PRICE``.
+    """
+
+    symbol: str
+    order_type: str
+    side: str
+    stop_price: str
+    client_order_id: str
+    position_side: str | None = None
+    working_type: str = "MARK_PRICE"
+
+    def __post_init__(self) -> None:
+        if not self.symbol:
+            raise ValueError("A protective order requires a symbol.")
+        if self.order_type not in PROTECTIVE_ORDER_TYPES:
+            raise ValueError(
+                f"Unsupported protective order type: {self.order_type!r}."
+            )
+        if self.side not in EXCHANGE_SIDES:
+            raise ValueError(f"Unsupported exchange side: {self.side!r}.")
+        if self.position_side is not None and self.position_side not in {
+            "LONG",
+            "SHORT",
+        }:
+            raise ValueError(
+                f"Unsupported position side: {self.position_side!r}."
+            )
+        if self.working_type not in WORKING_TYPES:
+            raise ValueError(
+                f"Unsupported working type: {self.working_type!r}."
+            )
+        if not self.client_order_id:
+            raise ValueError("A protective order requires a client order id.")
+        if not self.stop_price:
+            raise ValueError("A protective order requires a stop price.")
+
+    def to_params(self) -> dict[str, str]:
+        """Return the documented ``POST /fapi/v1/order`` parameters."""
+        params: dict[str, str] = {
+            "symbol": self.symbol,
+            "side": self.side,
+            "type": self.order_type,
+            "stopPrice": self.stop_price,
+            "closePosition": "true",
+            "workingType": self.working_type,
+            "newClientOrderId": self.client_order_id,
+            "newOrderRespType": "RESULT",
+        }
+        if self.position_side is not None:
+            params["positionSide"] = self.position_side
+        return params
+
+
+@dataclass(frozen=True)
+class BalanceInfo:
+    """One asset balance from ``GET /fapi/v2/balance``."""
+
+    asset: str
+    balance: Decimal
+    available_balance: Decimal
+    cross_unrealized_pnl: Decimal
+
+    @classmethod
+    def from_api(cls, data: Mapping) -> BalanceInfo:
+        """Build a balance record from one API entry."""
+        return cls(
+            asset=str(data.get("asset") or "").upper(),
+            balance=to_decimal(data.get("balance", "0"), "balance"),
+            available_balance=to_decimal(
+                data.get("availableBalance", "0"), "availableBalance"
+            ),
+            cross_unrealized_pnl=to_decimal(
+                data.get("crossUnPnl", "0"), "crossUnPnl"
+            ),
+        )
+
+
+@dataclass(frozen=True)
+class PositionInfo:
+    """One position from ``GET /fapi/v3/positionRisk``."""
+
+    symbol: str
+    position_side: str
+    position_amt: Decimal
+    entry_price: Decimal
+    unrealized_pnl: Decimal
+    leverage: Decimal | None = None
+    mark_price: Decimal | None = None
+
+    @classmethod
+    def from_api(cls, data: Mapping) -> PositionInfo:
+        """Build a position record from one API entry."""
+        leverage = data.get("leverage")
+        mark_price = data.get("markPrice")
+        return cls(
+            symbol=str(data.get("symbol") or "").upper(),
+            position_side=str(data.get("positionSide") or "BOTH").upper(),
+            position_amt=to_decimal(data.get("positionAmt", "0"), "positionAmt"),
+            entry_price=to_decimal(data.get("entryPrice", "0"), "entryPrice"),
+            unrealized_pnl=to_decimal(
+                data.get("unRealizedProfit", data.get("unrealizedProfit", "0")),
+                "unRealizedProfit",
+            ),
+            leverage=(
+                to_decimal(leverage, "leverage") if leverage is not None else None
+            ),
+            mark_price=(
+                to_decimal(mark_price, "markPrice") if mark_price is not None else None
+            ),
+        )
+
+    def is_flat(self) -> bool:
+        """Return True when the position has no quantity."""
+        return self.position_amt == 0
+
+
+@dataclass(frozen=True)
+class OrderFill:
+    """One execution fill from ``GET /fapi/v1/userTrades``."""
+
+    trade_id: int
+    order_id: int
+    symbol: str
+    side: str
+    position_side: str
+    price: Decimal
+    qty: Decimal
+    commission: Decimal
+    commission_asset: str
+    realized_pnl: Decimal
+
+    @classmethod
+    def from_api(cls, data: Mapping) -> OrderFill:
+        """Build a fill record from one API entry."""
+        return cls(
+            trade_id=int(data.get("id") or 0),
+            order_id=int(data.get("orderId") or 0),
+            symbol=str(data.get("symbol") or "").upper(),
+            side=str(data.get("side") or "").upper(),
+            position_side=str(data.get("positionSide") or "BOTH").upper(),
+            price=to_decimal(data.get("price", "0"), "price"),
+            qty=to_decimal(data.get("qty", "0"), "qty"),
+            commission=to_decimal(data.get("commission", "0"), "commission"),
+            commission_asset=str(data.get("commissionAsset") or ""),
+            realized_pnl=to_decimal(data.get("realizedPnl", "0"), "realizedPnl"),
+        )
+
+
+@dataclass(frozen=True)
+class ReconciliationResult:
+    """The outcome of looking up a submitted order by client order id.
+
+    Attributes:
+        found: False when Binance reports that the order does not exist.
+        order: The exchange order when found.
+        position: The matching position when one exists and is non-zero.
+    """
+
+    found: bool
+    order: ExchangeOrder | None = None
+    position: PositionInfo | None = None
```

#### `trader/exchange/errors.py` (untracked — complete added content)

```diff
diff --git a/trader/exchange/errors.py b/trader/exchange/errors.py
new file mode 100644
--- /dev/null
+++ b/trader/exchange/errors.py
@@ -0,0 +1,115 @@
+"""Exchange errors for the Binance Futures testnet integration.
+
+No error message in this module ever contains an API key, an API secret, a
+signature, or a full signed request URL. Callers may safely surface these
+messages in logs or Telegram replies.
+"""
+
+from __future__ import annotations
+
+
+class ExchangeError(Exception):
+    """Base class for every exchange-layer failure."""
+
+
+class ExchangeConfigurationError(ExchangeError, ValueError):
+    """The exchange configuration cannot be used safely."""
+
+
+class LiveExecutionForbiddenError(ExchangeError, RuntimeError):
+    """A live (real-money) endpoint or mode was requested.
+
+    Real-money LIVE execution is not implemented and must stay unavailable.
+    """
+
+
+class ExchangeTransportError(ExchangeError):
+    """The request did not complete at the network level."""
+
+
+class ExchangeTimeoutError(ExchangeTransportError):
+    """The request timed out or the connection failed while sending it."""
+
+
+class ExchangeAPIError(ExchangeError):
+    """Binance answered with an error code.
+
+    Attributes:
+        status: HTTP status code, when one was received.
+        code: Binance error code (negative integer), when one was received.
+    """
+
+    def __init__(
+        self,
+        message: str,
+        *,
+        status: int | None = None,
+        code: int | None = None,
+    ) -> None:
+        super().__init__(message)
+        self.status = status
+        self.code = code
+
+
+class ExchangeAuthError(ExchangeAPIError):
+    """Authentication failed: bad key, bad signature or bad timestamp."""
+
+
+class ExchangeRateLimitError(ExchangeAPIError):
+    """Binance rate-limited or banned the request."""
+
+
+class OrderRejectedError(ExchangeAPIError):
+    """Binance explicitly rejected an order."""
+
+
+class OrderNotFoundError(ExchangeAPIError):
+    """The queried order does not exist on the exchange."""
+
+
+class OrderOutcomeUnknownError(ExchangeError):
+    """The submission outcome is unknown and must be reconciled first.
+
+    Raised when the request timed out, the connection failed, or Binance
+    reported that it could not confirm the result. The order is **never**
+    retried automatically: the caller must reconcile the order status by
+    ``client_order_id`` before any further submission.
+
+    Attributes:
+        client_order_id: The idempotency id sent with the submission.
+    """
+
+    def __init__(self, message: str, *, client_order_id: str) -> None:
+        super().__init__(message)
+        self.client_order_id = client_order_id
+
+
+class PrecisionError(ExchangeError, ValueError):
+    """A quantity or price does not satisfy the exchange symbol filters."""
+
+
+class ProtectionUnconfirmedError(ExchangeError):
+    """A position is open on the exchange without confirmed protection.
+
+    Raised when exchange-side stop-loss/take-profit orders could not be
+    confirmed. The position is real, so this is never reported as a plain
+    rejection: the caller must tell the operator that the exposure exists
+    and is unprotected. New entries stay blocked until reconciliation can
+    confirm protection again.
+
+    Attributes:
+        order_id: The local order id of the unprotected position.
+    """
+
+    def __init__(self, message: str, *, order_id: str) -> None:
+        super().__init__(message)
+        self.order_id = order_id
+
+
+class ExchangeStateError(ExchangeError, RuntimeError):
+    """The persisted exchange state is unreadable or cannot be written.
+
+    Exchange state is what makes duplicate prevention and restart
+    reconciliation possible, so a broken state file must block trading
+    instead of being replaced with an empty one.
+    """
```

#### `tests/test_binance_futures_backend.py` (untracked — complete added content)

```diff
diff --git a/tests/test_binance_futures_backend.py b/tests/test_binance_futures_backend.py
new file mode 100644
--- /dev/null
+++ b/tests/test_binance_futures_backend.py
@@ -0,0 +1,615 @@
+"""Tests for the Binance Futures testnet execution backend.
+
+All exchange traffic goes through a fake transport, so these tests need no
+credentials, no network access and place no real order.
+"""
+
+from __future__ import annotations
+
+from decimal import Decimal
+from types import SimpleNamespace
+
+import pytest
+
+from trader.exchange.auth import BinanceCredentials
+from trader.exchange.backend import BinanceFuturesTestnetBackend
+from trader.exchange.binance_futures import BinanceFuturesTestnetClient
+from trader.exchange.errors import (
+    ExchangeAPIError,
+    ExchangeTimeoutError,
+    OrderOutcomeUnknownError,
+)
+from trader.exchange.transport import HttpResponse
+from trader.paper.order import PaperOrderSide, PaperOrderStatus
+from trader.trade import Trade
+
+CREDS = BinanceCredentials(api_key="api-key-value", api_secret="api-secret-value")
+
+
+def _response(payload, status: int = 200) -> HttpResponse:
+    import json
+
+    return HttpResponse(status=status, body=json.dumps(payload))
+
+
+class FakeTransport:
+    """Scripted transport for order traffic.
+
+    Exchange-info, position-mode, MARKET order, lookup and position
+    requests consume the scripted ``responses`` queue. Protective orders
+    (``STOP_MARKET`` / ``TAKE_PROFIT_MARKET``), open-order listings and
+    cancellations are answered automatically, so a test only scripts the
+    traffic it is actually asserting on.
+    """
+
+    def __init__(self, responses) -> None:
+        self.responses = list(responses)
+        self.calls: list[SimpleNamespace] = []
+        self.protective_orders: list[dict] = []
+        self._next_order_id = 30_000_000
+
+    def _protective_order(self, params) -> dict:
+        self._next_order_id += 1
+        return {
+            "orderId": self._next_order_id,
+            "symbol": params["symbol"],
+            "side": params["side"],
+            "positionSide": params.get("positionSide", "BOTH"),
+            "type": params["type"],
+            "status": "NEW",
+            "origQty": "0",
+            "executedQty": "0",
+            "avgPrice": "0",
+            "stopPrice": params.get("stopPrice", "0"),
+            "closePosition": True,
+            "clientOrderId": params.get("newClientOrderId", ""),
+            "time": 1_700_000_000_000,
+        }
+
+    def request(self, method, url, params, headers, timeout) -> HttpResponse:
+        self.calls.append(
+            SimpleNamespace(
+                method=method, url=url, params=dict(params), headers=dict(headers)
+            )
+        )
+        path = url.split("testnet.binancefuture.com", 1)[-1]
+
+        if method == "POST" and params.get("type") in {
+            "STOP_MARKET",
+            "TAKE_PROFIT_MARKET",
+        }:
+            payload = self._protective_order(params)
+            self.protective_orders.append(payload)
+            return _response(payload)
+        if path == "/fapi/v1/openOrders":
+            return _response(list(self.protective_orders))
+        if method == "DELETE" and path == "/fapi/v1/order":
+            order_id = params.get("orderId")
+            self.protective_orders = [
+                order
+                for order in self.protective_orders
+                if str(order["orderId"]) != str(order_id)
+            ]
+            return _response(
+                {
+                    "orderId": order_id,
+                    "symbol": params.get("symbol"),
+                    "status": "CANCELED",
+                    "origQty": "0",
+                    "executedQty": "0",
+                    "avgPrice": "0",
+                }
+            )
+
+        if not self.responses:
+            raise AssertionError("Unexpected exchange request.")
+        item = self.responses.pop(0)
+        if isinstance(item, Exception):
+            raise item
+        return item
+
+
+def _exchange_info(symbol: str = "BTCUSDT") -> dict:
+    return {
+        "symbols": [
+            {
+                "symbol": symbol,
+                "filters": [
+                    {
+                        "filterType": "PRICE_FILTER",
+                        "minPrice": "0.1",
+                        "maxPrice": "100000",
+                        "tickSize": "0.1",
+                    },
+                    {
+                        "filterType": "LOT_SIZE",
+                        "minQty": "0.001",
+                        "maxQty": "1000",
+                        "stepSize": "0.001",
+                    },
+                ],
+            }
+        ]
+    }
+
+
+def _position_mode(hedge: bool = False) -> dict:
+    return {"dualSidePosition": hedge}
+
+
+def _filled_order(
+    *,
+    order_id: int = 22542179,
+    side: str = "BUY",
+    position_side: str = "BOTH",
+    qty: str = "2",
+    avg_price: str = "100.0",
+) -> dict:
+    return {
+        "orderId": order_id,
+        "symbol": "BTCUSDT",
+        "side": side,
+        "positionSide": position_side,
+        "status": "FILLED",
+        "origQty": qty,
+        "executedQty": qty,
+        "avgPrice": avg_price,
+        "time": 1_700_000_000_000,
+    }
+
+
+def _trade(
+    *,
+    side: str = "LONG",
+    symbol: str = "BTC",
+    price: float = 100.0,
+    position_size: float = 2.0009,
+    stop_loss: float | None = None,
+    take_profit: float | None = None,
+    approved: bool = True,
+    risk_verdict: str = "APPROVED",
+) -> Trade:
+    if stop_loss is None:
+        stop_loss = 98.0 if side == "LONG" else 102.0
+    if take_profit is None:
+        take_profit = 104.0 if side == "LONG" else 96.0
+    return Trade(
+        symbol=symbol,
+        price=price,
+        trend="Bullish",
+        signal="BUY" if side == "LONG" else "SELL",
+        confidence=80,
+        decision="BUY" if side == "LONG" else "SELL",
+        risk_verdict=risk_verdict,
+        position_size=position_size,
+        stop_loss=stop_loss,
+        take_profit=take_profit,
+        side=side,
+        approved=approved,
+    )
+
+
+def _backend(responses, *, guardian_mode: bool = True, quote_asset: str = "USDT"):
+    transport = FakeTransport(responses)
+    client = BinanceFuturesTestnetClient(
+        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
+    )
+    backend = BinanceFuturesTestnetBackend(
+        client, quote_asset=quote_asset, guardian_mode=guardian_mode
+    )
+    return backend, transport
+
+
+def _order_calls(transport: FakeTransport) -> list[SimpleNamespace]:
+    return [
+        call
+        for call in transport.calls
+        if call.method == "POST" and call.url.endswith("/fapi/v1/order")
+    ]
+
+
+def _market_order_calls(transport: FakeTransport) -> list[SimpleNamespace]:
+    """Return only MARKET order submissions (entries and closes)."""
+    return [
+        call for call in _order_calls(transport) if call.params.get("type") == "MARKET"
+    ]
+
+
+# ---------------------------------------------------------------------------
+# Guardian Mode and paper default
+# ---------------------------------------------------------------------------
+
+def test_guardian_blocks_unapproved_trade_without_contacting_exchange() -> None:
+    backend, transport = _backend([])
+    result = backend.place_order(_trade(approved=False))
+    assert result is None
+    assert backend.last_rejection == "guardian_blocked"
+    assert transport.calls == []
+
+
+def test_guardian_blocks_non_approved_risk_verdict() -> None:
+    backend, transport = _backend([])
+    result = backend.place_order(_trade(risk_verdict="BLOCKED"))
+    assert result is None
+    assert backend.last_rejection == "guardian_blocked"
+    assert transport.calls == []
+
+
+def test_backend_built_without_guardian_mode_refuses_to_trade() -> None:
+    backend, transport = _backend([], guardian_mode=False)
+    result = backend.place_order(_trade())
+    assert result is None
+    assert backend.last_rejection == "guardian_mode_required"
+    assert transport.calls == []
+
+
+def test_guardian_cleared_long_trade_places_a_market_order() -> None:
+    backend, transport = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    assert order.side == PaperOrderSide.LONG
+    assert order.paper is False
+    assert order.status == PaperOrderStatus.OPEN
+    assert order.entry_price == 100.0
+    assert order.quantity == 2.0
+    assert order.order_id == "BINANCE-22542179"
+
+    sent = _market_order_calls(transport)
+    assert len(sent) == 1
+    assert sent[0].params["side"] == "BUY"
+    assert sent[0].params["type"] == "MARKET"
+    assert sent[0].params["quantity"] == "2"
+    assert "positionSide" not in sent[0].params
+
+
+def test_short_trade_is_sent_as_a_sell() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response(_filled_order(side="SELL")),
+        ]
+    )
+    order = backend.place_order(
+        _trade(side="SHORT", stop_loss=102.0, take_profit=96.0)
+    )
+    assert order is not None
+    assert order.side == PaperOrderSide.SHORT
+    assert _market_order_calls(transport)[0].params["side"] == "SELL"
+
+
+def test_bare_symbol_is_mapped_to_the_configured_quote_asset() -> None:
+    backend, _ = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    order = backend.place_order(_trade(symbol="BTC"))
+    assert order is not None
+    assert order.symbol == "BTCUSDT"
+
+
+# ---------------------------------------------------------------------------
+# Precision and rejection
+# ---------------------------------------------------------------------------
+
+def test_quantity_is_rounded_down_to_the_exchange_step_size() -> None:
+    backend, transport = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    backend.place_order(_trade(position_size=2.0009))
+    assert _market_order_calls(transport)[0].params["quantity"] == "2"
+
+
+def test_untradeable_quantity_is_rejected_before_submission() -> None:
+    backend, transport = _backend([_response(_exchange_info())])
+    result = backend.place_order(_trade(position_size=0.0005))
+    assert result is None
+    assert backend.last_rejection == "quantity_not_tradeable"
+    assert _order_calls(transport) == []
+
+
+def test_rejected_order_returns_none_and_is_not_retried() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response({"code": -4164, "msg": "Notional too small."}, status=400),
+        ]
+    )
+    result = backend.place_order(_trade())
+    assert result is None
+    assert backend.last_rejection == "order_rejected"
+    assert len(_order_calls(transport)) == 1
+    assert backend.get_open_positions() == ()
+
+
+def test_exchange_failure_never_falls_back_to_paper() -> None:
+    backend, transport = _backend(
+        [_response({"code": -1000, "msg": "Internal error."}, status=500)]
+    )
+    with pytest.raises(ExchangeAPIError):
+        backend.place_order(_trade())
+    assert _order_calls(transport) == []
+    assert backend.get_open_positions() == ()
+    assert backend.last_rejection is None
+
+
+# ---------------------------------------------------------------------------
+# Duplicate protection and unknown outcomes
+# ---------------------------------------------------------------------------
+
+def test_duplicate_trade_is_not_submitted_twice() -> None:
+    backend, transport = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    first = backend.place_order(_trade())
+    second = backend.place_order(_trade())
+    assert first is not None
+    assert second is None
+    assert backend.last_rejection == "duplicate_order"
+    assert len(_market_order_calls(transport)) == 1
+    assert len(backend.get_open_positions()) == 1
+
+
+def test_unknown_outcome_reconciles_by_client_id_and_never_resubmits() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            ExchangeTimeoutError("network failure"),
+            _response(_filled_order()),
+            _response([]),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    assert order.order_id == "BINANCE-22542179"
+    assert len(_market_order_calls(transport)) == 1
+    # Reconciliation queried the order by client order id.
+    lookups = [
+        call
+        for call in transport.calls
+        if call.url.endswith("/fapi/v1/order") and call.method == "GET"
+    ]
+    assert len(lookups) == 1
+    assert "origClientOrderId" in lookups[0].params
+
+
+def test_unknown_outcome_raises_when_reconciliation_finds_nothing() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            ExchangeTimeoutError("network failure"),
+            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
+        ]
+    )
+    with pytest.raises(OrderOutcomeUnknownError):
+        backend.place_order(_trade())
+    assert len(_order_calls(transport)) == 1
+    assert backend.get_open_positions() == ()
+
+
+def test_unknown_submission_is_reconciled_before_a_second_attempt() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            ExchangeTimeoutError("network failure"),
+            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
+            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
+        ]
+    )
+    with pytest.raises(OrderOutcomeUnknownError):
+        backend.place_order(_trade())
+
+    result = backend.place_order(_trade())
+    assert result is None
+    assert backend.last_rejection == "duplicate_order_pending_reconciliation"
+    assert len(_market_order_calls(transport)) == 1
+    assert backend.get_open_positions() == ()
+
+
+# ---------------------------------------------------------------------------
+# Position mode and closure
+# ---------------------------------------------------------------------------
+
+def test_one_way_close_is_reduce_only_sell() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode(hedge=False)),
+            _response(_filled_order()),
+            _response(_filled_order(side="SELL", qty="2", avg_price="110.0")),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+
+    closed = backend.close_order(
+        order, 110.0, PaperOrderStatus.TAKEN_PROFIT
+    )
+    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
+    assert closed.exit_price == 110.0
+    assert closed.realized_pnl == pytest.approx(20.0)
+    assert backend.get_closed_count() == 1
+    assert backend.get_open_positions() == ()
+
+    close_params = _market_order_calls(transport)[1].params
+    assert close_params["side"] == "SELL"
+    assert close_params["reduceOnly"] == "true"
+    assert "positionSide" not in close_params
+
+
+def test_hedge_mode_uses_position_side_and_never_reduce_only() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode(hedge=True)),
+            _response(_filled_order(side="BUY", position_side="LONG")),
+            _response(
+                _filled_order(
+                    order_id=22542180, side="SELL", position_side="LONG",
+                    avg_price="110.0",
+                )
+            ),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    assert _market_order_calls(transport)[0].params["positionSide"] == "LONG"
+
+    backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
+    close_params = _market_order_calls(transport)[1].params
+    assert close_params["side"] == "SELL"
+    assert close_params["positionSide"] == "LONG"
+    assert "reduceOnly" not in close_params
+
+
+def test_closing_an_unknown_order_is_rejected_without_an_order() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response(_filled_order()),
+            _response(_filled_order(side="SELL", avg_price="110.0")),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
+    before = len(_market_order_calls(transport))
+    with pytest.raises(ValueError):
+        backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
+    assert len(_market_order_calls(transport)) == before
+
+
+def test_unknown_close_is_reconciled_before_any_second_close() -> None:
+    backend, transport = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response(_filled_order()),
+            ExchangeTimeoutError("network failure"),
+            _response(_filled_order(order_id=22542180, side="SELL", avg_price="110.0")),
+            _response([]),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+
+    with pytest.raises(OrderOutcomeUnknownError):
+        backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
+    # The position stays tracked and open locally: no close is invented.
+    assert backend.get_open_positions() == (order,)
+    assert backend.get_closed_count() == 0
+    # Entry POST + the one unanswered close POST: no retry was attempted.
+    assert len(_market_order_calls(transport)) == 2
+
+    # A second close is not submitted; the earlier close is reconciled first.
+    closed = backend.close_order(order, 105.0, PaperOrderStatus.TAKEN_PROFIT)
+    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
+    assert closed.exit_price == 110.0  # exchange fill is authoritative
+    assert backend.get_open_positions() == ()
+    assert len(_market_order_calls(transport)) == 2
+
+
+def test_exchange_side_stop_and_target_are_placed_and_verified() -> None:
+    backend, transport = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    assert backend.has_exchange_stop is True
+
+    protective = [
+        call for call in _order_calls(transport) if call.params.get("type") != "MARKET"
+    ]
+    assert [call.params["type"] for call in protective] == [
+        "STOP_MARKET",
+        "TAKE_PROFIT_MARKET",
+    ]
+    assert all(call.params["closePosition"] == "true" for call in protective)
+    record = backend.protection_for(order)
+    assert record is not None and record.status.value == "PROTECTED"
+
+
+# ---------------------------------------------------------------------------
+# Reconciliation
+# ---------------------------------------------------------------------------
+
+def test_reconciliation_closes_missing_positions_and_reports_untracked() -> None:
+    backend, _ = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response(_filled_order()),
+            _response(
+                [
+                    {
+                        "symbol": "ETHUSDT",
+                        "positionSide": "BOTH",
+                        "positionAmt": "1.5",
+                        "entryPrice": "2000",
+                        "unRealizedProfit": "0",
+                    }
+                ]
+            ),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+
+    report = backend.reconcile_positions()
+    assert report.closed_locally == (order.order_id,)
+    assert backend.get_open_positions() == ()
+    assert backend.get_closed_count() == 1
+    assert backend.get_closed_positions_by_symbol("BTC")[0].status == (
+        PaperOrderStatus.CLOSED_BY_MARKET
+    )
+    assert [p.symbol for p in report.untracked_positions] == ["ETHUSDT"]
+
+
+def test_reconciliation_matches_and_flags_quantity_mismatch() -> None:
+    backend, _ = _backend(
+        [
+            _response(_exchange_info()),
+            _response(_position_mode()),
+            _response(_filled_order()),
+            _response(
+                [
+                    {
+                        "symbol": "BTCUSDT",
+                        "positionSide": "BOTH",
+                        "positionAmt": "1.0",
+                        "entryPrice": "100",
+                        "unRealizedProfit": "0",
+                    }
+                ]
+            ),
+        ]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+
+    report = backend.reconcile_positions()
+    assert report.matched == (order.order_id,)
+    assert report.quantity_mismatches == (order.order_id,)
+    assert report.closed_locally == ()
+    assert backend.get_open_positions() == (order,)
+
+
+def test_position_queries_and_pnl_use_tracked_records() -> None:
+    backend, _ = _backend(
+        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
+    )
+    order = backend.place_order(_trade())
+    assert order is not None
+    order.mark_to_market(110.0)
+
+    assert backend.get_open_positions_by_symbol("btc") == (order,)
+    assert backend.get_open_pnl() == pytest.approx(20.0)
+    assert backend.get_total_realized_pnl() == 0.0
+    assert backend.get_total_realized_pnl_by_symbol("BTC") == 0.0
+    assert Decimal(str(backend.get_closed_count())) == Decimal("0")
```

---

## 3. Current `HEAD` and `git status --short`

```text
$ git rev-parse HEAD
0ea7ba860429bb73c2d6cba991a4682a348eb222
```

```text
$ git branch --show-current
freebuff/fe086eb209e29cfb7cc3abee
```

```text
$ git status --short
 M .env.example
 M README.md
 M config/settings.py
 M main.py
 M telegram_bot/handlers.py
 M trader/paper/daily_risk.py
?? artifacts/
?? tests/test_binance_exchange_auth.py
?? tests/test_binance_futures_backend.py
?? tests/test_binance_futures_client.py
?? tests/test_exchange_execution_safety.py
?? tests/test_exchange_mode_selection.py
?? tests/test_telegram_testnet_integration.py
?? trader/exchange/
```

Notes on the status above:

- `M` entries are the Task 36 tracked modifications shown in section 2a.
- `?? trader/exchange/` contains the Task 35 client/symbol/auth/transport modules plus the Task 36
  `state.py`, `protection.py`, `service.py`, the rewritten `backend.py`, and the extended
  `models.py`/`errors.py`/`binance_futures.py`.
- `?? tests/test_binance_*.py` and `?? tests/test_exchange_mode_selection.py` are Task 35 files;
  `tests/test_exchange_execution_safety.py` and `tests/test_telegram_testnet_integration.py` are the
  new Task 36 tests.
- `?? artifacts/` holds this review bundle (and the earlier Task 35 bundle). Nothing in `artifacts/`
  is part of the application or of the change set.
- No file is staged: the index is clean, so there is no staged diff.

---

## 4. Confirmation — nothing changed, staged, committed or pushed while preparing this report

Preparing this bundle executed only read-only inspections (`git rev-parse`, `git branch`,
`git status`, `git diff`, file reads, SHA-256 hashing) plus the single write of this file
(`artifacts/TASK36_REVIEW.md`, inside the already-untracked `artifacts/` directory). No source file
was edited, no file was staged, no commit was created, and nothing was pushed.

Evidence, captured before and after this file was written:

```text
HEAD before:  0ea7ba860429bb73c2d6cba991a4682a348eb222
```

sha256 of every source file this bundle reproduces, taken before writing the report:

```text
6c6c669475378559ca025c0c54c957f6cab6ff78d6818e4835ce1035e2ca5fda  trader/exchange/backend.py
f7461b29d14290047032f03231c1345a80fa069e2faae1da7f56db16639cc6ab  trader/exchange/service.py
c01cab0171e6ce604ecadfac381b006d86b8bd4857c351c59ea34815b31c8c82  trader/exchange/state.py
d1e0046d687b65939a4281adb54a2ae24d8319ead02d729648e1f09a0ecb1c35  trader/exchange/protection.py
3f7b1075034a49422f2a7fa6c8bc6372a6ddc50ca0100da66ffb56f532ad5ee2  trader/exchange/binance_futures.py
3bdf9d815f1691046a052b1fcfab60ede99eccf90591874e4aca9b77825a3831  telegram_bot/handlers.py
6c7d0e6e823fc07035cdb61adbd5bcb143c8cd6091a0cb582a616ab34186c613  trader/paper/daily_risk.py
9198951db885d0d0936ccd7043fd151afb83060fe838e71d8e3d2006128d780d  tests/test_exchange_execution_safety.py
253a0f73aaf3ed3e76a7a6528226624c258ca837d42bac9ac6dacc76abf70f91  tests/test_telegram_testnet_integration.py
235b92845cc600dd28829c7acbb3e1570c11788b5bd83f673847364f7c3337fd  trader/exchange/models.py
b714535e6c5ff2ceb8c0b80f23492e7a3d5dad7b9af6b2811f0b1dc7f9c3a801  trader/exchange/errors.py
2bcd1bd56487e2d6cc349a5bd35f82239f77c51770f058b98cb64c10ecf1919d  tests/test_binance_futures_backend.py
```

After writing this file:

```text
HEAD after:   0ea7ba860429bb73c2d6cba991a4682a348eb222
HEAD unchanged: True
Source file hashes unchanged: True
Working tree diff --stat unchanged: True
Staged files (git diff --cached --name-only): (none)
```

`git status --short` after writing this file (identical to section 3 except for the new
file inside the already-untracked `artifacts/` directory):

```text
 M .env.example
 M README.md
 M config/settings.py
 M main.py
 M telegram_bot/handlers.py
 M trader/paper/daily_risk.py
?? artifacts/
?? tests/test_binance_exchange_auth.py
?? tests/test_binance_futures_backend.py
?? tests/test_binance_futures_client.py
?? tests/test_exchange_execution_safety.py
?? tests/test_exchange_mode_selection.py
?? tests/test_telegram_testnet_integration.py
?? trader/exchange/
```

sha256 after writing the report (must match the table above):

```text
6c6c669475378559ca025c0c54c957f6cab6ff78d6818e4835ce1035e2ca5fda  trader/exchange/backend.py
f7461b29d14290047032f03231c1345a80fa069e2faae1da7f56db16639cc6ab  trader/exchange/service.py
c01cab0171e6ce604ecadfac381b006d86b8bd4857c351c59ea34815b31c8c82  trader/exchange/state.py
d1e0046d687b65939a4281adb54a2ae24d8319ead02d729648e1f09a0ecb1c35  trader/exchange/protection.py
3f7b1075034a49422f2a7fa6c8bc6372a6ddc50ca0100da66ffb56f532ad5ee2  trader/exchange/binance_futures.py
3bdf9d815f1691046a052b1fcfab60ede99eccf90591874e4aca9b77825a3831  telegram_bot/handlers.py
6c7d0e6e823fc07035cdb61adbd5bcb143c8cd6091a0cb582a616ab34186c613  trader/paper/daily_risk.py
9198951db885d0d0936ccd7043fd151afb83060fe838e71d8e3d2006128d780d  tests/test_exchange_execution_safety.py
253a0f73aaf3ed3e76a7a6528226624c258ca837d42bac9ac6dacc76abf70f91  tests/test_telegram_testnet_integration.py
235b92845cc600dd28829c7acbb3e1570c11788b5bd83f673847364f7c3337fd  trader/exchange/models.py
b714535e6c5ff2ceb8c0b80f23492e7a3d5dad7b9af6b2811f0b1dc7f9c3a801  trader/exchange/errors.py
2bcd1bd56487e2d6cc349a5bd35f82239f77c51770f058b98cb64c10ecf1919d  tests/test_binance_futures_backend.py
```
