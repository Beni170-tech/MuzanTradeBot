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

Thread safety: the testnet position monitor reconciles on a worker thread
while Telegram commands place entries, close positions and set or clear the
emergency stop. Every one of those operations, and every state write, runs
under one re-entrant lock (``_lock``), so a reconciliation can never
interleave with a close or an entry. The lock is re-entrant because a close
may resolve an earlier pending close and a startup reconciliation ends in a
position reconciliation; it is never held across an ``await``, because this
backend is synchronous and the callers offload it to a thread.

Display/accounting records reuse :class:`~trader.paper.order.PaperOrder`
because the execution contract is expressed in those terms. Orders created
here carry ``paper=False`` and the exchange order id, so they can never be
confused with paper positions or persisted into the paper account file. The
exchange state is stored separately, through
:class:`~trader.exchange.state.ExchangeStateStore`.
"""

from __future__ import annotations

import copy
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Sequence

from config.settings import settings
from trader.exchange.auth import BinanceCredentials
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    EmergencyStopChangedError,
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
    INACTIVE_STATUSES,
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

#: A submission whose exchange-side order was positively cancelled or shown
#: terminal, so it can no longer cover the position it was placed for.
_STATE_NEUTRALISED = "neutralised"

#: Binance code for "this client order id is already in use". It means an
#: order exists under the id; it is never evidence that the order failed.
_DUPLICATE_CLIENT_ORDER_ID_CODE = -4116

#: Outcomes of submitting or reconciling one protective leg.
_LEG_RESTING = "resting"
_LEG_REJECTED = "rejected"
_LEG_UNRESOLVED = "unresolved"
_LEG_DUPLICATE = "duplicate"

#: Block reasons a completed reconciliation may clear for one symbol.
_RECOVERY_BLOCK_REASONS = frozenset(
    {"protection_unconfirmed", "protective_order_unresolved"}
)

#: Symbol-block reasons produced by position reconciliation (Task F7). Each
#: one is released only by positive exchange evidence that the condition it
#: describes is gone, never by a missing or unreadable reply.
_BLOCK_QUANTITY_MISMATCH = "quantity_mismatch"
_BLOCK_UNTRACKED_POSITION = "untracked_position"
_BLOCK_DUPLICATE_POSITION_KEY = "duplicate_position_key"

#: Every symbol block this reconciliation owns and may release itself.
_POSITION_BLOCK_REASONS = frozenset(
    {
        _BLOCK_QUANTITY_MISMATCH,
        _BLOCK_UNTRACKED_POSITION,
        _BLOCK_DUPLICATE_POSITION_KEY,
    }
)

#: Absolute tolerance for comparing a local quantity with the exchange's.
_QUANTITY_TOLERANCE = Decimal("1e-9")

#: Account-level reason set when exchange state cannot be read. Nothing about
#: the exchange is trustworthy after such a failure, so the whole account
#: stays closed to new entries until a reconciliation succeeds.
_BLOCK_EXCHANGE_STATE_UNVERIFIED = "exchange_state_unverified"

#: Prefix of a close client order id; used to tell closes from entries when
#: reconciling after a restart.
_CLOSE_ID_PREFIX = "MTB-CLOSE-"


@dataclass(frozen=True)
class TestnetAccountSummarySnapshot:
    """One consistent local account summary from a single balance read.

    ``open_positions`` contains deep copies detached from the backend's live
    records, so later mutations cannot change a summary after it is built.
    """

    initial_balance: float
    current_balance: float
    open_positions: tuple[PaperOrder, ...]
    closed_count: int
    total_realized_pnl: float
    open_pnl: float
    equity: float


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


#: Prefixes of the client ids minted for Algo Service protective legs.
_PROTECTIVE_ID_PREFIXES = ("MTB-SL-", "MTB-TP-")


def _is_protective_client_id(client_order_id: object) -> bool:
    """Return True when an id belongs to an Algo Service protective leg.

    Protective orders and regular orders are cancelled and looked up through
    different Binance endpoints, so the namespace is decided from the id
    that this backend itself minted.
    """
    return str(client_order_id or "").startswith(_PROTECTIVE_ID_PREFIXES)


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


def _quantities_match(exchange_quantity: object, local_quantity: object) -> bool:
    """Return True when a local quantity matches the exchange position size."""
    return (
        abs(abs(_as_decimal(exchange_quantity)) - abs(_as_decimal(local_quantity)))
        <= _QUANTITY_TOLERANCE
    )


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
        #: Serialises every state mutation and exchange operation. Re-entrant
        #: because the close, reconciliation and emergency paths call each
        #: other (a close may resolve a pending close; a startup
        #: reconciliation ends in a position reconciliation).
        self._lock = threading.RLock()
        self._client = client
        self._quote_asset = (quote_asset or "USDT").strip().upper()
        self._guardian_mode = bool(guardian_mode)
        self._initial_balance_override = initial_balance
        self._store = state_store

        self._open: dict[str, PaperOrder] = {}
        self._closed: list[PaperOrder] = []
        self._submissions: dict[str, str] = {}
        # Client order id -> exchange symbol, so an unresolved submission
        # can be attributed to exactly one symbol.
        self._submission_symbols: dict[str, str] = {}
        # Exchange symbol -> reason entries for that symbol stay blocked.
        self._symbol_blocks: dict[str, str] = {}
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
        #: Operator emergency stop. Persisted, and deliberately separate from
        #: ``_entries_blocked_reason``: reconciliation clears that field on
        #: positive evidence, but only an explicit operator action may clear
        #: this one.
        self._entries_locked_reason: str | None = None
        #: Count of emergency-stop engagements in this process. A /resume
        #: verification captures it and only clears the lock when it is
        #: unchanged, so a stop engaged mid-verification is never released.
        self._lock_epoch = 0
        with self._lock:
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
        self._submission_symbols = dict(snapshot.submission_symbols)
        self._symbol_blocks = dict(snapshot.symbol_blocks)
        self._pending_close = dict(snapshot.pending_close)
        self._pending_entries = dict(snapshot.pending_entries)
        self._protection = dict(snapshot.protection)
        self._hydrate_submission_symbols()
        self._entries_blocked_reason = snapshot.entries_blocked_reason
        self._entries_locked_reason = snapshot.entries_locked_reason
        if self._entries_blocked_reason:
            logger.warning(
                "Testnet execution starts with new entries blocked: %s.",
                self._entries_blocked_reason,
            )
        if self._entries_locked_reason:
            logger.warning(
                "Testnet execution starts under an emergency stop: %s.",
                self._entries_locked_reason,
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
            entries_locked_reason=self._entries_locked_reason,
            submission_symbols=dict(self._submission_symbols),
            symbol_blocks=dict(self._symbol_blocks),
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
        with self._lock:
            try:
                self._store.save(self._snapshot())
            except ExchangeStateError:
                self._block_entries("exchange_state_unwritable")
                raise

    def _persist_protection_state(self) -> None:
        """Try to persist protective-order state before an order is sent.

        Both protective POSTs must still be attempted when the disk is
        unwritable: the position is already filled, so placing its stop and
        target is more urgent than the lost record. The write is therefore
        best effort here only. ``_persist`` still blocks new entries on a
        failed write, and the confirmation and entry-final writes stay fatal,
        so a state that cannot be trusted still stops trading.
        """
        try:
            self._persist()
        except ExchangeStateError as exc:
            logger.warning(
                "Could not persist protective-order state before "
                "submission; continuing with protection: %s",
                exc,
            )

    def _persist_quietly(self) -> None:
        """Persist state without turning a disk failure into a new error."""
        try:
            self._persist()
        except ExchangeStateError as exc:
            logger.error("Could not persist the exchange state: %s", exc)

    def _block_entries(self, reason: str) -> None:
        """Stop new entries until reconciliation clears the block."""
        self._entries_blocked_reason = reason

    def _clear_entry_block(self) -> None:
        """Allow new entries again after a successful verification."""
        self._entries_blocked_reason = None

    def _block_symbol(self, symbol: str, reason: str) -> None:
        """Block new entries for one symbol until it is positively verified.

        A position safety block is never replaced by a lesser reason: the
        position reasons describe a condition that only exchange evidence
        can clear, so a later protection or entry warning must not hide it.
        """
        if not symbol:
            return
        current = self._symbol_blocks.get(symbol)
        if current in _POSITION_BLOCK_REASONS and reason not in _POSITION_BLOCK_REASONS:
            logger.warning(
                "Keeping the %s block on %s; it is not replaced by %s.",
                current,
                symbol,
                reason,
            )
            return
        self._symbol_blocks[symbol] = reason

    def _clear_recovery_block(self, symbol: str) -> None:
        """Clear a symbol's recovery block once nothing about it is open."""
        if self._symbol_blocks.get(symbol) not in _RECOVERY_BLOCK_REASONS:
            return
        if self._unresolved_for_symbol(symbol):
            return
        if self._unverified_protective_legs(symbol):
            # A leg that has only an exchange id cannot be tracked in the
            # submission ledger. Without positive evidence that the
            # exchange order is inactive or absent, the block must stay.
            return
        self._symbol_blocks.pop(symbol, None)

    def _record_submission(
        self, client_order_id: str, state: str, symbol: str | None = None
    ) -> None:
        """Write one submission-ledger state, remembering its symbol."""
        self._submissions[client_order_id] = state
        if symbol:
            self._submission_symbols[client_order_id] = symbol

    def _hydrate_submission_symbols(self) -> None:
        """Recover submission symbols from protective records and orders.

        State written before the symbol map existed still carries the
        mapping needed to attribute an unresolved leg to its symbol.
        """
        for order in list(self._open.values()) + list(self._closed):
            record = self._protection.get(order.order_id)
            if record is None:
                continue
            for client_order_id in (
                record.stop_client_order_id,
                record.take_profit_client_order_id,
            ):
                if client_order_id:
                    self._submission_symbols.setdefault(
                        client_order_id, order.symbol
                    )

    def emergency_stop(self, reason: str = "operator_emergency_stop") -> None:
        """Block every new entry until an operator explicitly resumes.

        The lock is persisted and is never cleared by reconciliation, so a
        later successful exchange read cannot silently re-enable entries.
        It gates the backend itself, not only the Telegram handlers.

        Args:
            reason: Operator-facing reason stored with the lock.

        Raises:
            ExchangeStateError: When the lock cannot be persisted. The
                in-memory lock is still set, so this process stays blocked.
        """
        with self._lock:
            # Every engagement advances the epoch, including one that lands
            # while an operator /resume is still verifying the account.
            self._lock_epoch += 1
            self._entries_locked_reason = (
                (reason or "").strip() or "operator_emergency_stop"
            )
            logger.error(
                "EMERGENCY STOP engaged: new entries are blocked (%s).",
                self._entries_locked_reason,
            )
            self._persist()

    def clear_emergency_stop(self, expected_epoch: int | None = None) -> None:
        """Release the operator emergency lock.

        Only an explicit operator action may call this, and only after
        reconciliation confirmed the account is clean. The in-memory lock is
        restored if the new state cannot be written.

        Args:
            expected_epoch: The :attr:`lock_epoch` captured before the
                verification started. When the epoch has moved, a newer
                emergency stop was engaged in the meantime and the lock is
                left untouched. ``None`` clears unconditionally.

        Raises:
            EmergencyStopChangedError: When the epoch moved since it was
                captured; the newer lock stays in force.
            ExchangeStateError: When the lock cannot be persisted; the lock
                stays in force.
        """
        with self._lock:
            if expected_epoch is not None and expected_epoch != self._lock_epoch:
                logger.warning(
                    "Refusing to release the emergency stop: lock epoch "
                    "moved from %s to %s while resuming.",
                    expected_epoch,
                    self._lock_epoch,
                )
                raise EmergencyStopChangedError(
                    "A newer emergency stop was engaged while resuming."
                )
            previous = self._entries_locked_reason
            self._entries_locked_reason = None
            try:
                self._persist()
            except ExchangeStateError:
                self._entries_locked_reason = previous
                raise
            logger.warning("Emergency stop released by an operator.")

    def block_new_entries(self, reason: str) -> None:
        """Block new entries until a successful reconciliation clears it.

        Used by the Telegram integration when a startup reconciliation
        cannot run (for example when the exchange is unreachable), so an
        unverified account never accepts a new position.
        """
        with self._lock:
            self._block_entries(reason)
            try:
                self._persist()
            except ExchangeStateError:
                logger.error(
                    "Could not persist the entry block reason %r.", reason
                )

    def record_mark(self, symbol: str, price: float) -> bool:
        """Record an analysis quote as the market mark for a position.

        The write happens under ``_lock``, so a mark is never applied while
        a close or a reconciliation is mutating the same ledger on another
        thread: it is either recorded before that operation starts or not
        at all. The current policy is unchanged: only a position without a
        mark receives the quote, and an existing mark is never overwritten
        here.

        Args:
            symbol: Bot or exchange symbol the quote belongs to.
            price: The validated quote from the analysis flow.

        Returns:
            True when the quote was recorded on at least one position,
            else False (no open position for the symbol, or every one of
            them already carries a mark).
        """
        wanted = self.to_exchange_symbol(symbol)
        changed = False
        with self._lock:
            for order in self._open.values():
                if order.symbol != wanted or order.mark_price is not None:
                    continue
                if order.mark_to_market(price):
                    changed = True
        return changed

    def get_closed_positions(self) -> Sequence[PaperOrder]:
        """Return every closed order, most recent first."""
        with self._lock:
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
        with self._lock:
            return self._last_rejection

    @property
    def entries_locked_reason(self) -> str | None:
        """The operator emergency lock's reason, or None when it is off."""
        with self._lock:
            return self._entries_locked_reason

    @property
    def lock_epoch(self) -> int:
        """How many emergency stops have been engaged in this process.

        Read under ``_lock`` so the value cannot be observed mid-engagement:
        the epoch and the lock reason are always updated together.
        """
        with self._lock:
            return self._lock_epoch

    def emergency_lock_snapshot(self) -> tuple[str | None, int]:
        """Return the emergency lock reason and epoch under one lock."""
        with self._lock:
            return self._entries_locked_reason, self._lock_epoch

    @property
    def entries_blocked_reason(self) -> str | None:
        """Why new entries are blocked, or None when they are allowed.

        Account-wide reasons keep their original meaning. When only some
        symbols are blocked, the shared reason is returned (or
        ``multiple_symbol_blocks`` when they differ) so existing callers that
        treat any non-None value as "entries blocked" stay correct. Use
        :attr:`symbol_entry_blocks` for the per-symbol detail.
        """
        with self._lock:
            if self._entries_locked_reason:
                return self._entries_locked_reason
            if self._entries_blocked_reason:
                return self._entries_blocked_reason
            if not self._symbol_blocks:
                return None
            reasons = sorted(set(self._symbol_blocks.values()))
            if len(reasons) == 1:
                return reasons[0]
            return "multiple_symbol_blocks"

    @property
    def symbol_entry_blocks(self) -> dict[str, str]:
        """Return the persisted per-symbol entry blocks."""
        with self._lock:
            return dict(self._symbol_blocks)

    def unresolved_submissions(self) -> tuple[dict[str, str | None], ...]:
        """Return every submission whose exchange outcome is unresolved.

        These are the legs an operator may still have to resolve manually;
        they are never silently retired.
        """
        with self._lock:
            return tuple(
                {
                    "client_order_id": client_order_id,
                    "symbol": self._submission_symbols.get(client_order_id),
                    "state": state,
                }
                for client_order_id, state in sorted(self._submissions.items())
                if state in _UNRESOLVED_STATES
            )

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
        with self._lock:
            return self._protection.get(str(order_id))

    def posture(self) -> str:
        """Return a short operator-facing summary of the account posture."""
        with self._lock:
            if self._entries_locked_reason:
                return f"ENTRIES BLOCKED ({self._entries_locked_reason})"
            if self._entries_blocked_reason:
                return f"ENTRIES BLOCKED ({self._entries_blocked_reason})"
            if self._symbol_blocks:
                detail = ", ".join(
                    f"{symbol}:{reason}"
                    for symbol, reason in sorted(self._symbol_blocks.items())
                )
                return f"ENTRIES BLOCKED for {detail}"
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
        with self._lock:
            return self._place_order(trade)

    def _place_order(self, trade: Trade) -> PaperOrder | None:
        """Place one entry; the caller holds ``_lock``."""
        self._last_rejection = None

        # F10: the operator emergency stop is checked before everything else,
        # including Guardian Mode. A stop must refuse even when the Guardian
        # gate is misconfigured open, and its reason is the one reported.
        if self._entries_locked_reason:
            return self._reject(self._entries_locked_reason)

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
        symbol_block = self._symbol_blocks.get(symbol)
        if symbol_block:
            return self._reject(symbol_block)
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

        # F7-C: at most one tracked order may own an exchange position key.
        # Without this invariant a second entry on the same symbol/side
        # merges into one exchange position that two local records both
        # claim, so any later close would be ambiguous. The Telegram gates
        # are not a backend guarantee.
        if self._tracked_for_key(self._position_key_for(symbol, side)) is not None:
            return self._reject("position_already_open")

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
        self._record_submission(client_order_id, _STATE_SUBMITTING, symbol)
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

        # D-F7-1: a retry that discovers the fill of an already tracked order
        # must adopt nothing and place no second protective pair.
        existing = self._open.get(f"BINANCE-{resolved.order_id}")
        if existing is not None:
            self._submissions[client_order_id] = _STATE_ACCEPTED
            self._pending_entries.pop(client_order_id, None)
            self._persist()
            return existing

        conflict = self._adoption_conflict(resolved)
        if conflict is not None:
            # D-F7-1: the exchange position for this key is already owned by
            # another tracked record. Adopting this fill would create a
            # second local record and a second STOP/TP pair over one
            # position, so the evidence stays unresolved and the symbol
            # stays blocked instead. Nothing is cancelled or closed.
            self._submissions[client_order_id] = _STATE_UNKNOWN
            self._block_symbol(resolved.symbol, _BLOCK_DUPLICATE_POSITION_KEY)
            logger.error(
                "Entry fill %s on %s is not adopted: the position is "
                "already owned by tracked order %s. Entries on %s stay "
                "blocked until the submission is reconciled.",
                resolved.order_id,
                resolved.symbol,
                conflict.order_id,
                resolved.symbol,
            )
            self._persist()
            return self._reject("position_already_open")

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

    def _safe_reconcile_protective(
        self, client_order_id: str
    ) -> ExchangeOrder | None:
        """Look up a protective leg through the Algo Service.

        Returns None when the exchange cannot answer. A ``-2013`` answer is
        also reported as None here and is never treated as proof that the
        order is dead: the caller consults the algo order history instead.
        """
        try:
            return self._client.get_protective_order(
                client_algo_id=client_order_id
            )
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

        A position whose protective orders were explicitly rejected is
        labelled ``UNCONFIRMED``, new entries are blocked, and a flatten is
        attempted so an unprotected exposure does not stay open. A leg whose
        outcome is merely unresolved instead blocks only its symbol and
        keeps the real position: a missing lookup is not a rejection.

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
        self._assign_protective_client_ids(order, record)
        # Both ids are durable before either POST: the id that identifies a
        # protective order must survive a timeout, a restart and a partial
        # close, because recovery depends on it.
        self._persist_protection_state()

        stop = self._submit_protective_leg(
            order,
            record,
            order_type="STOP_MARKET",
            stop_price=stop_price,
            leg="SL",
        )
        take = self._submit_protective_leg(
            order,
            record,
            order_type="TAKE_PROFIT_MARKET",
            stop_price=take_profit_price,
            leg="TP",
        )

        if stop == _LEG_DUPLICATE or take == _LEG_DUPLICATE:
            # A duplicate id means an order exists under it. Flattening on
            # that basis would close a position that may be protected, so
            # the leg stays unresolved and only this symbol is blocked.
            self._protection_unresolved(
                order, record, "protective_order_duplicate"
            )
            return record

        if stop != _LEG_RESTING or take != _LEG_RESTING:
            if _LEG_UNRESOLVED in (stop, take):
                # Neither the single-order lookup nor the order history could
                # say what happened. That is not a rejection: flattening here
                # could close a position whose protection is actually resting
                # and leave the protective orders behind as orphans. Block the
                # symbol and keep the real position instead.
                self._protection_unresolved(
                    order, record, "protective_order_unresolved"
                )
                return record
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
            return _LEG_RESTING

        client_order_id = (
            record.stop_client_order_id
            if leg == "SL"
            else record.take_profit_client_order_id
        ) or self._protective_client_order_id(order, leg)

        ledger_state = self._submissions.get(client_order_id)
        if ledger_state is not None:
            if ledger_state in {_STATE_REJECTED, _STATE_NEUTRALISED}:
                # This id is finished; resubmitting it is a repair that Task
                # 37 does not cover, so report it as not resting.
                return _LEG_REJECTED
            # Already attempted once: reconcile instead of resubmitting, and
            # never read a missing lookup as proof that the order is dead.
            return self._resolve_attempted_leg(
                order, record, leg, client_order_id
            )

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
        self._record_submission(
            client_order_id, _STATE_SUBMITTING, order.symbol
        )
        self._persist_protection_state()

        try:
            exchange_order = self._client.submit_protective_order(request)
        except OrderRejectedError as exc:
            if getattr(exc, "code", None) == _DUPLICATE_CLIENT_ORDER_ID_CODE:
                # -4116: an order already exists under this id. It is not a
                # rejection, so reconcile it and keep the leg unresolved
                # until the exchange can be positively verified.
                self._record_submission(
                    client_order_id, _STATE_UNKNOWN, order.symbol
                )
                record.notes.append(
                    f"{leg.lower()}_duplicate_client_order_id"
                )
                resolved = self._resolve_attempted_leg(
                    order, record, leg, client_order_id
                )
                if resolved == _LEG_RESTING:
                    return _LEG_RESTING
                return _LEG_DUPLICATE
            self._record_submission(
                client_order_id, _STATE_REJECTED, order.symbol
            )
            return _LEG_REJECTED
        except OrderOutcomeUnknownError:
            self._record_submission(
                client_order_id, _STATE_UNKNOWN, order.symbol
            )
            # A timeout is not a rejection. The single-order lookup can miss
            # an order that is in fact resting, so the algo order history is
            # consulted before the leg is reported unresolved.
            return self._resolve_attempted_leg(
                order, record, leg, client_order_id
            )
        except ExchangeError as exc:
            self._record_submission(
                client_order_id, _STATE_UNKNOWN, order.symbol
            )
            record.notes.append(f"{leg.lower()}_submit_failed: {type(exc).__name__}")
            return _LEG_UNRESOLVED

        return self._record_protective_accept(order, record, leg, exchange_order)

    def _resolve_attempted_leg(
        self,
        order: PaperOrder,
        record: ProtectiveOrders,
        leg: str,
        client_order_id: str,
    ) -> str:
        """Resolve an already-attempted protective leg without resubmitting.

        A single ``-2013`` answer is not proof that the order does not
        exist, so the order history is consulted before the leg is reported
        unresolved.

        Returns:
            One of :data:`_LEG_RESTING`, :data:`_LEG_REJECTED` or
            :data:`_LEG_UNRESOLVED`.
        """
        reconciled = self._safe_reconcile_protective(client_order_id)
        if reconciled is not None:
            return self._record_protective_accept(
                order, record, leg, reconciled
            )

        historical = self._history_order(client_order_id, order.symbol)
        if historical is not None:
            if historical.is_terminal() and historical.status in INACTIVE_STATUSES:
                return _LEG_REJECTED
            return self._record_protective_accept(
                order, record, leg, historical
            )

        # Neither witness can say what happened: keep it unresolved.
        self._record_submission(client_order_id, _STATE_UNKNOWN, order.symbol)
        return _LEG_UNRESOLVED

    def _record_protective_accept(
        self,
        order: PaperOrder,
        record: ProtectiveOrders,
        leg: str,
        exchange_order: ExchangeOrder,
    ) -> str:
        """Record an accepted protective order id.

        Returns:
            One of :data:`_LEG_RESTING`, :data:`_LEG_REJECTED` or
            :data:`_LEG_UNRESOLVED`, so an unknown state is never reported
            as a rejection.
        """
        if exchange_order.status not in RESTING_STATUSES:
            record.notes.append(
                f"{leg.lower()}_status={exchange_order.status or 'unknown'}"
            )
            if (
                exchange_order.is_terminal()
                and exchange_order.status in INACTIVE_STATUSES
            ):
                return _LEG_REJECTED
            return _LEG_UNRESOLVED
        if leg == "SL":
            record.stop_order_id = exchange_order.order_id
            record.stop_client_order_id = exchange_order.client_order_id
        else:
            record.take_profit_order_id = exchange_order.order_id
            record.take_profit_client_order_id = exchange_order.client_order_id
        self._record_submission(
            exchange_order.client_order_id
            or self._protective_client_order_id(order, leg),
            _STATE_ACCEPTED,
            order.symbol,
        )
        return _LEG_RESTING

    def _assign_protective_client_ids(
        self, order: PaperOrder, record: ProtectiveOrders
    ) -> None:
        """Assign the durable ids used by both protective legs."""
        if record.stop_client_order_id is None:
            record.stop_client_order_id = self._protective_client_order_id(
                order, "SL"
            )
        if record.take_profit_client_order_id is None:
            record.take_profit_client_order_id = (
                self._protective_client_order_id(order, "TP")
            )

    def _protective_client_order_id(self, order: PaperOrder, leg: str) -> str:
        """Build the deterministic id that prevents duplicate protection.

        The quantity is deliberately excluded: the id identifies one
        protection leg for the lifetime of a position, so a partial fill or
        a partial close never mints a different id for the same exposure.
        """
        payload = f"{order.order_id}|{leg}"
        digest = uuid.uuid5(uuid.NAMESPACE_DNS, payload).hex[:12].upper()
        return f"MTB-{leg}-{digest}"

    def _algo_open_orders(
        self, symbol: str | None = None
    ) -> list[ExchangeOrder] | None:
        """Return the exchange's resting algo orders, or None."""
        try:
            return self._client.get_open_protective_orders(symbol)
        except ExchangeError:
            return None

    def _open_orders(self, symbol: str | None = None) -> list[ExchangeOrder] | None:
        """Return every resting order, regular and algo, or None.

        Conditional orders were moved to the Algo Service, so a flat symbol
        can only be proven clear when both listings are available and empty.
        """
        try:
            regular = self._client.get_open_orders(symbol)
            algo = self._client.get_open_protective_orders(symbol)
        except ExchangeError:
            return None
        return list(regular) + list(algo)

    def _open_order_statuses(self, symbol: str | None = None) -> dict[int, str] | None:
        """Return exchange order id -> status for resting orders, or None."""
        open_orders = self._open_orders(symbol)
        if open_orders is None:
            return None
        return {order.order_id: order.status for order in open_orders}

    def _history_order(
        self, client_order_id: str, symbol: str
    ) -> ExchangeOrder | None:
        """Return one order from the matching exchange history, if listed."""
        try:
            if _is_protective_client_id(client_order_id):
                history = self._client.get_all_protective_orders(symbol)
            else:
                history = self._client.get_all_orders(symbol)
        except ExchangeError:
            return None
        return next(
            (
                order
                for order in history
                if order.client_order_id == client_order_id
            ),
            None,
        )

    def _protection_unresolved(
        self, order: PaperOrder, record: ProtectiveOrders, reason: str
    ) -> None:
        """Handle unverified protection: block the symbol, never flatten.

        Used when the exchange hints that an order may exist (a duplicate
        client order id). Flattening on that basis could close a position
        whose protection is in place, and could leave the protective orders
        behind as orphans.
        """
        record.mark_unconfirmed(reason)
        _set_protection_note(order, ProtectionStatus.UNCONFIRMED)
        order.notes.append(f"protection_failure={reason}")
        self._block_symbol(order.symbol, "protective_order_unresolved")
        logger.error(
            "Testnet position %s has unverified protection (%s); new "
            "entries on %s are blocked until it is reconciled.",
            order.order_id,
            reason,
            order.symbol,
        )
        try:
            self._persist()
        except ExchangeStateError:
            logger.error(
                "Could not persist the unverified protection for %s.",
                order.order_id,
            )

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
            result = self._submit_reduce_only_close(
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
        if result.is_open():
            # F7-A: only the exchange-confirmed reduction happened. Any
            # remainder is still an open, unprotected exposure, so it is
            # never reported as flattened.
            order.notes.append("flatten_residual_exposure")
            logger.error(
                "Flatten of testnet position %s left residual exposure "
                "open; entries stay blocked.",
                order.order_id,
            )
            return False
        order.notes.append("flattened_unprotected")
        return True

    def _cancel_protection(self, order: PaperOrder) -> None:
        """Cancel a position's protective orders after a confirmed close.

        Cancellation only removes orders; it never submits a closing order,
        so it can never reverse a position. Stop-loss and take-profit are
        tracked independently, and a leg only counts as gone when the
        exchange positively reported it inactive or has no such order at
        all.

        A leg whose cancellation failed or could not be confirmed is left
        ``UNKNOWN`` in the submission ledger, the protection record is
        marked ``UNCONFIRMED``, and the symbol stays blocked. That keeps the
        orphan ``closePosition`` order out of the cancelled report, makes
        startup recovery retry it, and stops a new entry on that symbol
        while it could still act on a future position.
        """
        record = self._protection.get(order.order_id)
        if record is None:
            return

        def cancelled_leg_unconfirmed(
            leg: str, client_order_id: str | None, reason: str
        ) -> None:
            """Record one leg whose cancellation is not proven."""
            if client_order_id:
                self._record_submission(
                    client_order_id, _STATE_UNKNOWN, order.symbol
                )
            record.notes.append(f"{leg}_cancel_failed: {reason}")
            record.mark_unconfirmed("protective_orders_cancel_failed")
            self._block_symbol(order.symbol, "protective_order_unresolved")

        legs = (
            ("sl", record.stop_order_id, record.stop_client_order_id),
            (
                "tp",
                record.take_profit_order_id,
                record.take_profit_client_order_id,
            ),
        )
        inactive = 0
        for leg, order_id, client_order_id in legs:
            if order_id is None and client_order_id is None:
                # Nothing was ever resting for this leg.
                inactive += 1
                continue
            try:
                if order_id is not None:
                    cancelled = self._client.cancel_protective_order(
                        order.symbol, algo_id=order_id
                    )
                else:
                    # No exchange id was ever recorded: cancel by the
                    # persisted client algo id so an orphan is not left
                    # resting under the position that just closed.
                    cancelled = self._client.cancel_protective_order(
                        order.symbol, client_algo_id=client_order_id
                    )
            except OrderNotFoundError:
                if order_id is None:
                    # D2: only an exchange-assigned algo id makes -2011 /
                    # -2013 reliable proof that this order does not exist.
                    # A miss on a client id whose accept was never seen is
                    # not proof, so this leg counts as neither cancelled nor
                    # absent: it stays unverified and the symbol stays
                    # blocked until the order history says otherwise.
                    if (
                        client_order_id
                        and self._submissions.get(client_order_id)
                        not in _UNRESOLVED_STATES
                    ):
                        # Keep an already-unresolved entry exactly as it is;
                        # anything else must not look settled.
                        self._record_submission(
                            client_order_id, _STATE_UNKNOWN, order.symbol
                        )
                    if f"{leg}_cancel_not_found" not in record.notes:
                        record.notes.append(f"{leg}_cancel_not_found")
                    if f"{leg}_cancel_unverified" not in record.notes:
                        record.notes.append(f"{leg}_cancel_unverified")
                    record.mark_unconfirmed(
                        "protective_orders_cancel_unverified"
                    )
                    self._block_symbol(
                        order.symbol, "protective_order_unresolved"
                    )
                    continue
                # The exchange has no such order, so it covers nothing.
                inactive += 1
                if f"{leg}_cancel_not_found" not in record.notes:
                    record.notes.append(f"{leg}_cancel_not_found")
                if (
                    client_order_id
                    and self._submissions.get(client_order_id)
                    in _UNRESOLVED_STATES
                ):
                    self._record_submission(
                        client_order_id, _STATE_NEUTRALISED, order.symbol
                    )
                continue
            except ExchangeError as exc:
                logger.warning(
                    "Could not cancel protective order %s for %s: %s",
                    order_id or client_order_id,
                    order.order_id,
                    exc,
                )
                cancelled_leg_unconfirmed(
                    leg, client_order_id, type(exc).__name__
                )
                continue
            if cancelled.status not in INACTIVE_STATUSES:
                # An answer that does not confirm the cancellation is not
                # evidence that the leg is gone.
                cancelled_leg_unconfirmed(
                    leg,
                    client_order_id,
                    f"status={cancelled.status or 'unknown'}",
                )
                continue
            inactive += 1
            if f"{leg}_cancelled" not in record.notes:
                record.notes.append(f"{leg}_cancelled")
            if (
                client_order_id
                and self._submissions.get(client_order_id) in _UNRESOLVED_STATES
            ):
                # A confirmed cancellation is positive evidence the leg can
                # no longer cover anything.
                self._record_submission(
                    client_order_id, _STATE_NEUTRALISED, order.symbol
                )
        if (
            inactive == len(legs)
            and "protective_orders_cancelled" not in record.notes
        ):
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
        with self._lock:
            return self._close_order(order, exit_price, status, exit_at)

    def _close_order(
        self,
        order: PaperOrder,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder:
        """Close one position; the caller holds ``_lock``."""
        if order is None or self._open.get(str(getattr(order, "order_id", ""))) is None:
            raise ValueError("Order is not an open position on this backend.")
        if status not in _CLOSE_STATUSES:
            raise ValueError(f"Unsupported close status: {status!r}.")
        if not is_valid_exit_price(exit_price):
            raise ValueError("exit_price must be a finite, strictly positive number.")

        tracked = self._open[order.order_id]

        # F7-C: closing one of several local records that share a single
        # exchange position would reduce an exposure they all claim and
        # could close far more than the record being closed. Refuse and keep
        # the symbol blocked so no entry is added on top of the ambiguity.
        position_key = self._position_key(tracked)
        sharing = tuple(
            other.order_id
            for other in self._open.values()
            if self._position_key(other) == position_key
        )
        if len(sharing) > 1:
            self._block_symbol(tracked.symbol, _BLOCK_DUPLICATE_POSITION_KEY)
            self._persist_quietly()
            raise ValueError(
                "More than one tracked order shares the exchange position "
                f"{position_key}; reconcile before closing."
            )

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

        if self._mode() == "HEDGE":
            # F7-A: hedge-mode orders carry no ``reduceOnly``, so a close
            # larger than the real position would open a reverse position.
            # The exchange quantity is authoritative: never send more than
            # it holds, and never send a close when it holds nothing.
            exchange_quantity = self._exchange_position_quantity(tracked)
            if exchange_quantity <= 0:
                self._block_symbol(tracked.symbol, _BLOCK_QUANTITY_MISMATCH)
                self._persist_quietly()
                raise ValueError(
                    "The exchange reports no open position for this key; "
                    "reconcile before closing."
                )
            if exchange_quantity < _as_decimal(quantity):
                try:
                    quantity = filters.quantize_quantity(
                        float(exchange_quantity), reference_price=exit_price
                    )
                except PrecisionError as exc:
                    raise ValueError(str(exc)) from None
                tracked.notes.append(
                    "close_quantity_capped "
                    f"local={format_decimal(_as_decimal(tracked.quantity))} "
                    f"exchange={format_decimal(exchange_quantity)}"
                )
                self._block_symbol(tracked.symbol, _BLOCK_QUANTITY_MISMATCH)
                logger.error(
                    "Close for %s capped at the exchange position %s; "
                    "entries on %s stay blocked until reconciled.",
                    tracked.order_id,
                    exchange_quantity,
                    tracked.symbol,
                )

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

        self._record_submission(close_id, _STATE_SUBMITTING, tracked.symbol)
        # Record the unanswered close before sending it, so a crash can be
        # reconciled and a second close is never sent meanwhile.
        self._pending_close[tracked.order_id] = close_id
        self._persist()

        try:
            exchange_order = self._client.submit_market_order(request)
        except OrderRejectedError:
            self._record_submission(close_id, _STATE_REJECTED, tracked.symbol)
            self._pending_close.pop(tracked.order_id, None)
            self._persist()
            raise
        except (ExchangeAuthError, ExchangeRateLimitError):
            self._record_submission(close_id, _STATE_UNKNOWN, tracked.symbol)
            self._persist()
            raise
        except OrderOutcomeUnknownError:
            self._record_submission(close_id, _STATE_UNKNOWN, tracked.symbol)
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
        *,
        verified_flat: bool = False,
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
            self._record_submission(close_id, _STATE_UNKNOWN, tracked.symbol)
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
            self._record_submission(close_id, _STATE_ACCEPTED, tracked.symbol)
            self._pending_close.pop(tracked.order_id, None)
            self._persist()
            return tracked

        self._finalise_close(
            tracked,
            close_id,
            exchange_order,
            status,
            exit_at,
            exit_price,
            verified_flat=verified_flat,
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
        *,
        verified_flat: bool = False,
    ) -> bool:
        """Record a fully confirmed close and retire its protection.

        F7-A: the local record can under-state the real exposure (for
        example after a reduction made elsewhere). Recording a full close and
        cancelling both protective legs would then leave the remaining
        exposure on the exchange with nothing protecting it. The exchange is
        therefore asked once more, and any positive remainder keeps the
        position open, protected and blocked instead of silently closed.

        Args:
            verified_flat: True when the caller already holds positive
                evidence that no exchange position exists for this key.

        Returns:
            True when the position was fully closed and finalised.

        Raises:
            OrderOutcomeUnknownError: When the close was accepted but the
                remaining exposure could not be verified. Nothing is
                cancelled and the position stays open.
        """
        residual: Decimal
        if verified_flat:
            residual = Decimal(0)
        else:
            try:
                residual = self._exchange_position_quantity(tracked)
            except ExchangeError as exc:
                logger.error(
                    "Could not verify the remaining exchange exposure for "
                    "%s: %s",
                    tracked.order_id,
                    exc,
                )
                self._record_submission(close_id, _STATE_UNKNOWN, tracked.symbol)
                self._persist_quietly()
                raise OrderOutcomeUnknownError(
                    "The close was accepted but the remaining exchange "
                    "exposure could not be verified; reconcile before any "
                    "further submission.",
                    client_order_id=close_id,
                ) from exc

        if residual > 0:
            tracked.quantity = float(residual)
            tracked.notes.append(
                f"close_residual_exposure={format_decimal(residual)}"
            )
            self._record_submission(close_id, _STATE_ACCEPTED, tracked.symbol)
            self._pending_close.pop(tracked.order_id, None)
            self._block_symbol(tracked.symbol, _BLOCK_QUANTITY_MISMATCH)
            logger.error(
                "Close on %s left %s of exchange exposure open; the "
                "position stays tracked and protected and entries on %s "
                "are blocked until it is reconciled.",
                tracked.order_id,
                residual,
                tracked.symbol,
            )
            self._persist_quietly()
            return False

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
        self._record_submission(close_id, _STATE_ACCEPTED, tracked.symbol)
        self._cancel_protection(tracked)
        self._persist()
        return True

    def _settle_pending_close(
        self, tracked: PaperOrder, close_id: str
    ) -> None:
        """Retire an unanswered close that can no longer act on anything.

        Only called after the exchange reported the position flat and both
        open-order listings (regular and algo) came back empty, so the close
        order cannot reduce a position or open a new one. The submission is
        settled so a stale close cannot keep account-wide entries blocked;
        the local close itself is applied by the caller.
        """
        self._pending_close.pop(tracked.order_id, None)
        self._record_submission(close_id, _STATE_NEUTRALISED, tracked.symbol)
        tracked.notes.append(f"close_settled_unconfirmed={close_id}")

    def _clear_retired_pending_closes(
        self, client_order_ids: Sequence[str]
    ) -> None:
        """Drop pending-close entries whose close was positively retired.

        Called only once every unresolved leg of a flat symbol has terminal
        evidence, so the close order can no longer reduce the position or
        open one. Without this a retired close stayed in ``pending_close``
        forever and was restored on the next start even though its ledger
        entry was already neutralised.
        """
        retired = set(client_order_ids)
        for order_id, close_id in list(self._pending_close.items()):
            if close_id not in retired:
                continue
            self._pending_close.pop(order_id, None)
            logger.warning(
                "Cleared pending close %s for order %s after positive "
                "retirement.",
                close_id,
                order_id,
            )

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
        with self._lock:
            return self._startup_reconcile()

    def _startup_reconcile(self) -> ReconciliationReport:
        """Resolve in-flight orders, then reconcile; holds ``_lock``."""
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

            exchange_order = result.order
            if not result.found or exchange_order is None:
                # A single "does not exist" answer is not proof that the
                # order never reached the exchange. The order history is
                # the only witness that can settle it; without a positive
                # answer the entry stays unresolved and blocks its symbol.
                exchange_order = self._history_order(client_order_id, symbol)
                if exchange_order is None or exchange_order.executed_qty <= 0:
                    self._record_submission(
                        client_order_id, _STATE_UNKNOWN, symbol
                    )
                    self._block_symbol(symbol, "entry_order_unresolved")
                    continue

            resolved = self._resolve_fill(symbol, exchange_order)
            if resolved.executed_qty <= 0 or resolved.is_open():
                self._submissions[client_order_id] = _STATE_UNKNOWN
                self._block_entries("entry_order_unresolved")
                continue

            existing = f"BINANCE-{resolved.order_id}"
            if existing in self._open:
                self._submissions[client_order_id] = _STATE_ACCEPTED
                self._pending_entries.pop(client_order_id, None)
                continue

            conflict = self._adoption_conflict(resolved)
            if conflict is not None:
                # D-F7-1: keep the unresolved evidence and refuse to create a
                # second record or a second protective pair for this key.
                self._submissions[client_order_id] = _STATE_UNKNOWN
                self._block_symbol(
                    resolved.symbol, _BLOCK_DUPLICATE_POSITION_KEY
                )
                logger.error(
                    "Unresolved entry %s on %s is not adopted at startup: "
                    "the position is already owned by tracked order %s.",
                    client_order_id,
                    resolved.symbol,
                    conflict.order_id,
                )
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
        """Reconcile tracked records with the exchange, failing closed.

        D-F7-2: a failed exchange-state read is never evidence that a symbol
        is flat, and it never leaves the entry gate permissive. The
        account-level block is set (and persisted) before the error is
        re-raised, so a caller that swallows ``ExchangeError`` still cannot
        place a new entry until a reconciliation succeeds.

        Returns:
            The reconciliation report.

        Raises:
            ExchangeError: When the exchange state cannot be read. New
                entries stay blocked until a later reconciliation succeeds.
        """
        with self._lock:
            try:
                return self._reconcile_positions()
            except ExchangeError:
                if self._entries_blocked_reason is None:
                    self._block_entries(_BLOCK_EXCHANGE_STATE_UNVERIFIED)
                self._persist_quietly()
                raise

    def _reconcile_positions(self) -> ReconciliationReport:
        """Compare tracked orders with the exchange's positions and orders.

        Local records with no exchange position are closed as
        ``CLOSED_BY_MARKET`` at their last recorded mark (or entry price when
        no mark exists). Exchange positions the bot does not track are
        reported and never adopted automatically, and they block new entries
        for their symbol until they are gone. A tracked order whose local
        quantity disagrees with the exchange position blocks its symbol too,
        and so does a symbol where two tracked orders claim one position.
        Open positions without confirmed protective orders are reported and
        block new entries.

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

        # Protective orders live on the Algo Service, so only the algo open
        # list can confirm them. A missing list is never proof that a leg is
        # alive or dead: it marks the position unprotected and blocks entries.
        algo_open_orders = self._algo_open_orders()
        algo_statuses = (
            {order.order_id: order.status for order in algo_open_orders}
            if algo_open_orders is not None
            else {}
        )
        resting_by_client_id = {
            order.client_order_id: order
            for order in (algo_open_orders or ())
            if order.client_order_id
        }

        matched: list[str] = []
        closed_locally: list[str] = []
        mismatches: list[str] = []
        unprotected: list[str] = []
        mismatch_symbols: set[str] = set()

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
                            verified_flat=True,
                        )
                        continue
                    # F4b: the close is unanswered, but the exchange has no
                    # position for it and neither open-order listing holds
                    # anything, so this close can neither reduce nor open
                    # exposure. Settle it instead of leaving a submission
                    # that would block entries forever.
                    if self._open_orders(order.symbol) == []:
                        self._settle_pending_close(order, pending)
                price = float(order.mark_price or order.entry_price)
                order.record_exit(price, PaperOrderStatus.CLOSED_BY_MARKET)
                order.notes.append("reconciled: no exchange position")
                self._open.pop(order_id, None)
                self._closed.append(order)
                self._cancel_protection(order)
                closed_locally.append(order_id)
                continue

            matched.append(order_id)
            if not _quantities_match(position.position_amt, order.quantity):
                # F7-A: the exchange size is the authoritative evidence. A
                # local record that disagrees with it may under-state a real
                # exposure (closing it would cancel protection over an
                # unprotected remainder) or over-state one. Either way the
                # symbol is closed to new entries until it is reconciled.
                mismatches.append(order_id)
                mismatch_symbols.add(order.symbol)
                note = (
                    f"quantity_divergence local={order.quantity} "
                    f"exchange={position.position_amt}"
                )
                if note not in order.notes:
                    order.notes.append(note)
                logger.error(
                    "Tracked order %s on %s records quantity %s but the "
                    "exchange reports %s; entries on %s stay blocked until "
                    "the exposure is reconciled.",
                    order_id,
                    order.symbol,
                    order.quantity,
                    position.position_amt,
                    order.symbol,
                )

            record = self._protection.get(order_id)
            if record is None:
                record = ProtectiveOrders()
                self._protection[order_id] = record
            # Adopt a protective order that is resting under its persisted
            # client id: a lost accept response must never be read as "the
            # order does not exist".
            self._adopt_protective_legs(
                record, resting_by_client_id, order.symbol
            )
            if record.is_confirmed_by(algo_statuses):
                record.mark_protected()
                _set_protection_note(order, ProtectionStatus.PROTECTED)
                self._clear_recovery_block(order.symbol)
            else:
                record.mark_unconfirmed("protective_order_missing")
                _set_protection_note(order, ProtectionStatus.UNCONFIRMED)
                unprotected.append(order_id)
                # A recovery reason must never hide a position block: the
                # position condition cannot be proven gone by protection
                # evidence, and _release_position_blocks owns its release.
                self._symbol_blocks.setdefault(
                    order.symbol, "protection_unconfirmed"
                )

        tracked_keys = {self._position_key(order) for order in self._open.values()}
        untracked = tuple(
            position for key, position in live.items() if key not in tracked_keys
        )
        untracked_symbols = {position.symbol for position in untracked}
        for position in untracked:
            # F7-B: report only, never adopt. The position is real and has no
            # local owner, so every new entry on its symbol could compound an
            # exposure this bot cannot protect or close.
            logger.error(
                "Exchange position %s %s (%s) is not tracked by this bot; "
                "entries on %s are blocked until it is gone. It is never "
                "adopted automatically.",
                position.symbol,
                position.position_side,
                position.position_amt,
                position.symbol,
            )

        # F7-C: two tracked records claiming one exchange position make every
        # close ambiguous, so the symbol stays blocked until one owns the key.
        key_counts: dict[tuple[str, str], int] = {}
        for order in self._open.values():
            key = self._position_key(order)
            key_counts[key] = key_counts.get(key, 0) + 1
        duplicate_symbols = {
            key[0] for key, count in key_counts.items() if count > 1
        }
        for symbol in sorted(duplicate_symbols):
            logger.error(
                "More than one tracked order shares an exchange position on "
                "%s; entries and closes stay refused until it is "
                "reconciled.",
                symbol,
            )

        # A symbol whose position is gone and whose protective legs are
        # still unresolved is only unblocked with positive evidence that
        # nothing can fire any more. Every failure keeps it blocked.
        for symbol in self._recovery_symbols():
            tracked = self._has_tracked_position(symbol, live)
            if self._neutralise_symbol(symbol, live):
                self._symbol_blocks.pop(symbol, None)
            elif self._unresolved_for_symbol(symbol):
                if not tracked:
                    # The symbol is flat but its legs are still unverified,
                    # so it stays blocked until positive evidence arrives.
                    self._symbol_blocks.setdefault(
                        symbol, "protective_order_unresolved"
                    )
            elif not tracked:
                # Nothing about this flat symbol is unresolved any more;
                # the block described a position that no longer exists.
                self._clear_recovery_block(symbol)

        # F7: release an F7 block only on this pass's positive evidence that
        # its condition is gone. Protection blocks belong to the recovery
        # loop above and are left untouched here.
        self._release_position_blocks(
            mismatch_symbols, untracked_symbols, duplicate_symbols
        )

        if (
            not unprotected
            and not self._has_unresolved_submissions()
            and not self._symbol_blocks
        ):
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

    def _release_position_blocks(
        self,
        mismatch_symbols: set[str],
        untracked_symbols: set[str],
        duplicate_symbols: set[str],
    ) -> None:
        """Set or clear the F7 symbol blocks from this pass's evidence.

        A block is released only when the same reconciliation pass shows that
        the condition no longer exists, and a symbol blocked for protection
        keeps its own reason so the recovery loop can still verify it.
        """
        candidates = (
            set(self._symbol_blocks)
            | mismatch_symbols
            | untracked_symbols
            | duplicate_symbols
        )
        for symbol in sorted(candidates):
            current = self._symbol_blocks.get(symbol)
            if current is not None and current not in _POSITION_BLOCK_REASONS:
                continue
            # D-F7-1: an unresolved submission can still be adopted into a
            # duplicate, so the duplicate block is only released once that
            # evidence is settled too.
            pending_adoption = (
                current == _BLOCK_DUPLICATE_POSITION_KEY
                and bool(self._unresolved_for_symbol(symbol))
            )
            if symbol in duplicate_symbols or pending_adoption:
                desired: str | None = _BLOCK_DUPLICATE_POSITION_KEY
            elif symbol in untracked_symbols:
                desired = _BLOCK_UNTRACKED_POSITION
            elif symbol in mismatch_symbols:
                desired = _BLOCK_QUANTITY_MISMATCH
            else:
                desired = None
            if desired is None:
                if self._symbol_blocks.pop(symbol, None) is not None:
                    logger.warning(
                        "Released the %s block on %s after positive "
                        "reconciliation evidence.",
                        current,
                        symbol,
                    )
            elif current != desired:
                self._symbol_blocks[symbol] = desired

    def _has_unresolved_submissions(self) -> bool:
        """Return True while any submission outcome is unresolved."""
        return any(state in _UNRESOLVED_STATES for state in self._submissions.values())

    def _adopt_protective_legs(
        self,
        record: ProtectiveOrders,
        resting_by_client_id: dict[str, ExchangeOrder],
        symbol: str,
    ) -> None:
        """Fill in missing exchange ids for legs that are resting now.

        A leg that is resting under its persisted client id is positive
        proof that the submission succeeded, so its ledger state is
        corrected too instead of being left unresolved.
        """
        for client_order_id, attribute in (
            (record.stop_client_order_id, "stop_order_id"),
            (record.take_profit_client_order_id, "take_profit_order_id"),
        ):
            if not client_order_id or getattr(record, attribute) is not None:
                continue
            found = resting_by_client_id.get(client_order_id)
            if found is None:
                continue
            setattr(record, attribute, found.order_id)
            self._record_submission(client_order_id, _STATE_ACCEPTED, symbol)

    def _has_tracked_position(
        self, symbol: str, live: dict[tuple[str, str], PositionInfo]
    ) -> bool:
        """Return True when a position on ``symbol`` is tracked or open."""
        if any(order.symbol == symbol for order in self._open.values()):
            return True
        return any(position_symbol == symbol for position_symbol, _ in live)

    def _unresolved_for_symbol(self, symbol: str) -> tuple[str, ...]:
        """Return the unresolved client order ids attributed to a symbol."""
        return tuple(
            client_order_id
            for client_order_id, state in self._submissions.items()
            if state in _UNRESOLVED_STATES
            and self._submission_symbols.get(client_order_id) == symbol
        )

    def _protective_exchange_id(
        self, symbol: str, client_order_id: str
    ) -> int | None:
        """Return the recorded exchange id for a protective client id."""
        for order in list(self._open.values()) + list(self._closed):
            if order.symbol != symbol:
                continue
            record = self._protection.get(order.order_id)
            if record is None:
                continue
            if record.stop_client_order_id == client_order_id:
                return record.stop_order_id
            if record.take_profit_client_order_id == client_order_id:
                return record.take_profit_order_id
        return None

    def _unverified_protective_legs(
        self, symbol: str
    ) -> tuple[tuple[str, int, ProtectiveOrders], ...]:
        """Return a flat symbol's legs known only by exchange id.

        A record written before client ids were persisted (or edited by
        hand) can hold an ``algoId`` with no matching client id. Such a leg
        has no submission-ledger entry, so recovery must verify the exchange
        order itself before the symbol's block may be cleared.

        Returns:
            ``(leg, exchange id, record)`` for every protective leg that
            still needs positive evidence that it is inactive or absent.
        """
        legs: list[tuple[str, int, ProtectiveOrders]] = []
        for order in list(self._open.values()) + list(self._closed):
            if order.symbol != symbol:
                continue
            record = self._protection.get(order.order_id)
            if record is None or record.status is ProtectionStatus.PROTECTED:
                continue
            for leg, order_id, client_order_id in (
                ("sl", record.stop_order_id, record.stop_client_order_id),
                (
                    "tp",
                    record.take_profit_order_id,
                    record.take_profit_client_order_id,
                ),
            ):
                if order_id is None or client_order_id is not None:
                    continue
                if (
                    f"{leg}_cancelled" in record.notes
                    or f"{leg}_cancel_not_found" in record.notes
                ):
                    continue
                legs.append((leg, order_id, record))
        return tuple(legs)

    def _recovery_symbols(self) -> tuple[str, ...]:
        """Return the symbols that need a positive recovery decision."""
        symbols = set(self._symbol_blocks)
        for client_order_id, state in self._submissions.items():
            if state not in _UNRESOLVED_STATES:
                continue
            symbol = self._submission_symbols.get(client_order_id)
            if symbol:
                symbols.add(symbol)
        return tuple(sorted(symbols))

    def _neutralise_symbol(
        self,
        symbol: str,
        live: dict[tuple[str, str], PositionInfo],
    ) -> bool:
        """Retire a flat symbol's unresolved legs, or leave it blocked.

        A symbol is only released when every unresolved leg has positive
        terminal evidence (a confirmed cancellation or a terminal status in
        the exchange's order history), the flat symbol has no open order left
        and no tracked position remains. A missing lookup, an empty
        open-orders answer or an API failure is never enough on its own.

        Returns:
            True only when the symbol was positively neutralised.
        """
        if any(order.symbol == symbol for order in self._open.values()):
            return False
        if any(position_symbol == symbol for position_symbol, _ in live):
            return False

        unresolved = self._unresolved_for_symbol(symbol)
        untracked = self._unverified_protective_legs(symbol)
        if not unresolved and not untracked:
            return False

        terminal: dict[str, str] = {}
        #: Leg name -> evidence that its exchange order is gone.
        verified_legs: dict[str, str] = {}

        # 1. Cancel each unresolved order through its own endpoint.
        for client_order_id in unresolved:
            algo_id = (
                self._protective_exchange_id(symbol, client_order_id)
                if _is_protective_client_id(client_order_id)
                else None
            )
            try:
                if algo_id is not None:
                    # The exchange id is the strongest identifier available:
                    # the exchange assigned it to this very order.
                    cancelled = self._client.cancel_protective_order(
                        symbol, algo_id=algo_id
                    )
                elif _is_protective_client_id(client_order_id):
                    cancelled = self._client.cancel_protective_order(
                        symbol, client_algo_id=client_order_id
                    )
                else:
                    cancelled = self._client.cancel_order(
                        symbol, client_order_id=client_order_id
                    )
            except OrderNotFoundError:
                if algo_id is not None:
                    # -2013 for an exchange-assigned algo id is positive
                    # absence. A miss on a client id whose accept was never
                    # seen is not, so that leg still needs history.
                    terminal[client_order_id] = "NOT_FOUND"
                continue
            except ExchangeError:
                return False
            if cancelled.status in INACTIVE_STATUSES:
                terminal[client_order_id] = cancelled.status

        # Legs tracked only by exchange id are verified the same way, but
        # through ``algoId``: nothing else can prove them gone.
        for leg, order_id, _record in untracked:
            try:
                cancelled = self._client.cancel_protective_order(
                    symbol, algo_id=order_id
                )
            except OrderNotFoundError:
                verified_legs[leg] = "NOT_FOUND"
            except ExchangeError:
                return False
            else:
                if cancelled.status in INACTIVE_STATUSES:
                    verified_legs[leg] = cancelled.status

        # 2. Neutralise anything else still resting on the flat symbol.
        # Conditional orders are not covered by cancel_all_open_orders.
        try:
            self._client.cancel_all_open_orders(symbol)
            self._client.cancel_all_protective_orders(symbol)
        except ExchangeError:
            return False

        try:
            remaining = self._client.get_open_orders(symbol)
            remaining_algo = self._client.get_open_protective_orders(symbol)
        except ExchangeError:
            return False
        if remaining or remaining_algo:
            return False

        # 3. Require positive historical evidence for every leg. Regular and
        # conditional orders have separate histories; both must be readable
        # so an absence is never read as proof that an order is dead.
        try:
            history = self._client.get_all_orders(symbol)
            algo_history = self._client.get_all_protective_orders(symbol)
        except ExchangeError:
            return False
        historical = {
            order.client_order_id: order
            for order in list(history) + list(algo_history)
            if order.client_order_id
        }

        for client_order_id in unresolved:
            status = terminal.get(client_order_id)
            if status is None:
                found = historical.get(client_order_id)
                if found is None or found.status not in INACTIVE_STATUSES:
                    # Unverified: keep the state and the block exactly as
                    # they are. Never retire an order on an absence.
                    logger.warning(
                        "Protective leg %s on %s is still unverified; "
                        "entries for that symbol stay blocked.",
                        client_order_id,
                        symbol,
                    )
                    return False
                status = found.status
            self._record_submission(
                client_order_id, _STATE_NEUTRALISED, symbol
            )
            logger.warning(
                "Neutralised protective leg %s on %s (status %s).",
                client_order_id,
                symbol,
                status,
            )

        for leg, order_id, record in untracked:
            status = verified_legs.get(leg)
            if status is None:
                # The exchange never positively retired this leg.
                logger.warning(
                    "Protective leg %s (exchange id %s) on %s is still "
                    "unverified; entries for that symbol stay blocked.",
                    leg,
                    order_id,
                    symbol,
                )
                return False
            note = (
                f"{leg}_cancel_not_found"
                if status == "NOT_FOUND"
                else f"{leg}_cancelled"
            )
            if note not in record.notes:
                record.notes.append(note)
            logger.warning(
                "Neutralised protective leg %s on %s (exchange id %s, "
                "status %s).",
                leg,
                symbol,
                order_id,
                status,
            )

        # D1: a close order that was just positively retired can no longer
        # act on any position, so its pending-close entry must not outlive
        # it in memory or across a restart. Nothing is cleared earlier: an
        # unverified leg still returns False above and keeps the pending
        # close exactly as it was.
        self._clear_retired_pending_closes(unresolved)
        return True

    def _position_for(
        self, order: PaperOrder, live: dict[tuple[str, str], PositionInfo]
    ) -> PositionInfo | None:
        """Return the exchange position matching a tracked order."""
        side = "LONG" if order.side == PaperOrderSide.LONG else "SHORT"
        for key in ((order.symbol, side), (order.symbol, "BOTH")):
            if key in live:
                return live[key]
        return None

    def _position_key_for(self, symbol: str, side: str) -> tuple[str, str]:
        """Return the exchange position key for one symbol and trade side."""
        if self._mode() == "HEDGE":
            return (symbol, side)
        return (symbol, "BOTH")

    def _tracked_for_key(
        self, position_key: tuple[str, str]
    ) -> PaperOrder | None:
        """Return the tracked order occupying one exchange position key."""
        for order in self._open.values():
            if self._position_key(order) == position_key:
                return order
        return None

    def _adoption_conflict(
        self, exchange_order: ExchangeOrder
    ) -> PaperOrder | None:
        """Return the tracked order that already owns a fill's position key.

        D-F7-1: fills discovered by a retry or by startup recovery are
        adopted through a different path than placement, and adoption places
        protective orders. They must obey the same one-record-per-position
        invariant, or one position would carry two STOP/TP pairs.
        """
        side = "LONG" if exchange_order.side == "BUY" else "SHORT"
        return self._tracked_for_key(
            self._position_key_for(exchange_order.symbol, side)
        )

    def _exchange_position_quantity(self, order: PaperOrder) -> Decimal:
        """Return the exchange's absolute size for a tracked order's key.

        The exchange is the authority on how much exposure really exists. A
        key that is absent from the listing, or flat, is zero.

        Raises:
            ExchangeError: When the positions cannot be read.
        """
        key = self._position_key(order)
        for position in self._client.get_positions():
            if (
                (position.symbol, position.position_side) == key
                and not position.is_flat()
            ):
                return abs(position.position_amt)
        return Decimal(0)

    def _position_key(self, order: PaperOrder) -> tuple[str, str]:
        """Return the exchange key a tracked order corresponds to."""
        side = "LONG" if order.side == PaperOrderSide.LONG else "SHORT"
        return self._position_key_for(order.symbol, side)

    # ------------------------------------------------------------------
    # State queries (ExecutionBackend contract)
    # ------------------------------------------------------------------

    def get_open_positions(self) -> Sequence[PaperOrder]:
        """Return a snapshot of the tracked open orders."""
        with self._lock:
            return tuple(self._open.values())

    # NOTE: ``get_closed_positions`` and the other query methods below are
    # beyond the ExecutionBackend protocol; they exist so the Telegram
    # adapter can render history without reaching into private state.

    def get_open_positions_by_symbol(self, symbol: str) -> Sequence[PaperOrder]:
        """Return tracked open orders for one symbol."""
        wanted = self.to_exchange_symbol(symbol)
        with self._lock:
            return tuple(o for o in self._open.values() if o.symbol == wanted)

    def get_closed_positions_by_symbol(self, symbol: str) -> Sequence[PaperOrder]:
        """Return closed orders for one symbol, most recent first."""
        wanted = self.to_exchange_symbol(symbol)
        with self._lock:
            closed = [o for o in self._closed if o.symbol == wanted]
        closed.sort(key=lambda o: o.exit_at or o.created_at, reverse=True)
        return tuple(closed)

    def get_total_realized_pnl(self) -> float:
        """Return realized PnL across locally closed orders."""
        with self._lock:
            return sum(o.realized_pnl for o in self._closed)

    def get_total_realized_pnl_by_symbol(self, symbol: str) -> float:
        """Return realized PnL for one symbol across locally closed orders."""
        wanted = self.to_exchange_symbol(symbol)
        with self._lock:
            return sum(o.realized_pnl for o in self._closed if o.symbol == wanted)

    def get_open_pnl(self) -> float:
        """Return unrealized PnL at each position's last recorded mark."""
        total = 0.0
        with self._lock:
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
        with self._lock:
            return len(self._closed)

    def get_equity(self) -> float:
        """Return wallet balance plus unrealized PnL at recorded marks."""
        return self.get_current_balance() + self.get_open_pnl()

    def summary_snapshot(self) -> TestnetAccountSummarySnapshot:
        """Return one consistent account summary from a single balance read.

        The wallet balance HTTP request runs before ``_lock`` is taken. All
        local state, including ``_initial_balance_override``, is read under
        one lock acquisition. Open positions are deep-copied while that lock
        is held so callers receive stable snapshots rather than references to
        live mutable records.
        """
        balance = self._balance()
        with self._lock:
            current_balance = float(balance.balance)
            override = self._initial_balance_override
            initial_balance = (
                current_balance if override is None else float(override)
            )
            open_positions = tuple(
                copy.deepcopy(order) for order in self._open.values()
            )
            closed_count = len(self._closed)
            total_realized_pnl = sum(o.realized_pnl for o in self._closed)
            open_pnl = 0.0
            for order in open_positions:
                if order.mark_price is None:
                    continue
                open_pnl += order.unrealized_pnl_for(order.mark_price)
            return TestnetAccountSummarySnapshot(
                initial_balance=initial_balance,
                current_balance=current_balance,
                open_positions=open_positions,
                closed_count=closed_count,
                total_realized_pnl=total_realized_pnl,
                open_pnl=open_pnl,
                equity=current_balance + open_pnl,
            )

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
