# Task 35 review bundle — Binance USDⓈ-M Futures testnet integration

Repository: MuzanTradeBot  
Branch: freebuff/fe086eb209e29cfb7cc3abee  
HEAD: 0ea7ba860429bb73c2d6cba991a4682a348eb222

This bundle contains the complete current-worktree source of the five requested files, the complete `git diff`, `git status --short`, and the full-suite result.

## `trader/exchange/backend.py`

```python
"""``ExecutionBackend`` adapter for Binance USDⓈ-M Futures testnet.

This backend routes placement and closure through the existing
:class:`trader.execution.contract.ExecutionBackend` contract while keeping
every exchange-specific concern here, away from Telegram handlers, strategy,
risk management and the paper broker.

Safety properties:

- Guardian Mode is mandatory: an unapproved trade is never sent.
- Duplicate submissions are blocked by a deterministic ``clientOrderId``
  plus a submission ledger. A re-submission of the same trade returns
  ``None`` without contacting the order endpoint.
- If an earlier submission's outcome is unknown, the backend reconciles it
  by client order id before doing anything else. It never blindly retries.
- Paper trading is never used as a fallback: an exchange failure surfaces as
  an error or an explicit rejection reason.
- No exchange-side stop-loss/take-profit order is placed, so nothing assumes
  an exchange stop is active. Stops and targets stay bot-side, exactly as in
  paper trading (see ``has_exchange_stop``).
- No leverage endpoint is called anywhere.

Display/accounting records reuse :class:`~trader.paper.order.PaperOrder`
because the execution contract is expressed in those terms. Orders created
here carry ``paper=False`` and the exchange order id, so they can never be
confused with paper positions or persisted into the paper account file.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Sequence

from config.settings import settings
from trader.exchange.auth import BinanceCredentials
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeConfigurationError,
    ExchangeError,
    LiveExecutionForbiddenError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
    PrecisionError,
)
from trader.exchange.models import ExchangeOrder, MarketOrderRequest, PositionInfo
from trader.exchange.symbols import SymbolFilters, format_decimal
from trader.exchange.transport import HttpTransport
from trader.execution.contract import ExecutionBackend
from trader.paper.order import PaperOrder, PaperOrderSide, PaperOrderStatus
from trader.paper.rules import is_valid_exit_price, validate_paper_trade

if TYPE_CHECKING:
    from trader.trade import Trade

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
    """

    matched: tuple[str, ...] = ()
    closed_locally: tuple[str, ...] = ()
    quantity_mismatches: tuple[str, ...] = ()
    untracked_positions: tuple[PositionInfo, ...] = ()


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


class BinanceFuturesTestnetBackend(ExecutionBackend):
    """Testnet execution backend implementing ``ExecutionBackend``.

    Args:
        client: A testnet-only Binance Futures client.
        quote_asset: Quote asset appended to bare bot symbols such as ``BTC``.
        guardian_mode: Guardian Mode gate. Must stay True; a False value
            makes every placement refuse instead of trading unchecked.
        initial_balance: Optional starting balance override. When omitted the
            first observed wallet balance is used.
    """

    def __init__(
        self,
        client: BinanceFuturesTestnetClient,
        *,
        quote_asset: str = "USDT",
        guardian_mode: bool = True,
        initial_balance: float | None = None,
    ) -> None:
        self._client = client
        self._quote_asset = (quote_asset or "USDT").strip().upper()
        self._guardian_mode = bool(guardian_mode)
        self._initial_balance_override = initial_balance

        self._open: dict[str, PaperOrder] = {}
        self._closed: list[PaperOrder] = []
        self._submissions: dict[str, str] = {}
        # Tracked order id -> unanswered close client order id. While an
        # entry exists, no second close order may be sent for that position.
        self._pending_close: dict[str, str] = {}
        self._filters: dict[str, SymbolFilters] = {}
        self._position_mode: str | None = None
        self._last_rejection: str | None = None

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
    def has_exchange_stop(self) -> bool:
        """False: the backend never places an exchange-side stop order.

        Stop-loss and take-profit handling stays bot-side (the paper monitor's
        gap-aware exit logic), so nothing here may assume an exchange stop is
        protecting the position.
        """
        return False

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------

    def place_order(self, trade: Trade) -> PaperOrder | None:
        """Submit an approved trade as a testnet MARKET order.

        Args:
            trade: An approved, Guardian-cleared trade.

        Returns:
            The open order on a confirmed fill, or ``None`` for an ordinary
            refusal (Guardian block, invalid trade, duplicate, rejected
            order, untradeable quantity). The reason is available from
            :attr:`last_rejection`.

        Raises:
            OrderOutcomeUnknownError: When the submission outcome cannot be
                confirmed. The order is never retried; reconcile first.
            ExchangeError: When the exchange is unavailable.
        """
        self._last_rejection = None

        if not self._guardian_mode:
            return self._reject("guardian_mode_required")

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

        self._submissions[client_order_id] = _STATE_SUBMITTING
        try:
            exchange_order = self._client.submit_market_order(request)
        except OrderRejectedError:
            self._submissions[client_order_id] = _STATE_REJECTED
            return self._reject("order_rejected")
        except OrderOutcomeUnknownError:
            self._submissions[client_order_id] = _STATE_UNKNOWN
            # Reconcile before reporting failure; never resubmit.
            result = self._safe_reconcile(symbol, client_order_id)
            if (
                result is not None
                and result.order is not None
                and result.order.executed_qty > 0
            ):
                adopted = self._adopt_entry(trade, symbol, side, result.order)
                self._submissions[client_order_id] = _STATE_ACCEPTED
                return adopted
            raise

        return self._finalise_entry(
            trade, symbol, side, client_order_id, exchange_order
        )

    def _finalise_entry(
        self,
        trade: Trade,
        symbol: str,
        side: str,
        client_order_id: str,
        exchange_order: ExchangeOrder,
    ) -> PaperOrder | None:
        """Confirm the fill (querying status once if needed) and track it."""
        if exchange_order.executed_qty <= 0:
            # No resubmission: only verify what the exchange reports.
            try:
                exchange_order = self._client.get_order(
                    symbol, order_id=exchange_order.order_id
                )
            except ExchangeError:
                exchange_order = exchange_order

        if exchange_order.executed_qty <= 0:
            self._submissions[client_order_id] = _STATE_ACCEPTED
            return self._reject("order_not_filled")

        order = self._adopt_entry(trade, symbol, side, exchange_order)
        self._submissions[
            exchange_order.client_order_id or client_order_id
        ] = _STATE_ACCEPTED
        return order

    def _adopt_entry(
        self,
        trade: Trade,
        symbol: str,
        side: str,
        exchange_order: ExchangeOrder,
    ) -> PaperOrder:
        """Build and track an open order from a confirmed exchange fill."""
        fill_price = float(exchange_order.avg_price)
        entry_price = fill_price if fill_price > 0 else float(trade.price)
        quantity = float(exchange_order.executed_qty)
        if quantity <= 0:
            quantity = float(trade.position_size)

        order = PaperOrder(
            order_id=f"BINANCE-{exchange_order.order_id}",
            symbol=symbol,
            side=(
                PaperOrderSide.LONG if side == "LONG" else PaperOrderSide.SHORT
            ),
            quantity=quantity,
            entry_price=entry_price,
            stop_loss=float(trade.stop_loss),
            take_profit=float(trade.take_profit),
            initial_risk_distance=abs(entry_price - float(trade.stop_loss)),
            trade=trade,
            paper=False,
            status=PaperOrderStatus.OPEN,
        )
        order.filled_at = _format_ms(exchange_order.time_ms)
        order.notes = [
            "binance-futures-testnet",
            f"exchange_order_id={exchange_order.order_id}",
            f"client_order_id={exchange_order.client_order_id}",
            "stop=bot_side_no_exchange_stop",
        ]
        self._open[order.order_id] = order
        return order

    def _handle_existing_submission(
        self,
        trade: Trade,
        symbol: str,
        side: str,
        client_order_id: str,
        ledger_state: str,
    ) -> PaperOrder | None:
        """Refuse a duplicate, reconciling an unknown outcome first."""
        if ledger_state in {_STATE_SUBMITTING, _STATE_UNKNOWN}:
            result = self._safe_reconcile(symbol, client_order_id)
            if result is not None and result.order is not None:
                if result.order.executed_qty > 0:
                    adopted = self._adopt_entry(
                        trade, symbol, side, result.order
                    )
                    self._submissions[client_order_id] = _STATE_ACCEPTED
                    return adopted
                if result.order.is_open():
                    self._submissions[client_order_id] = _STATE_ACCEPTED
                    return self._reject("duplicate_order")
            return self._reject("duplicate_order_pending_reconciliation")

        return self._reject("duplicate_order")

    def _safe_reconcile(
        self, symbol: str, client_order_id: str
    ):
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
    # Closure
    # ------------------------------------------------------------------

    def close_order(
        self,
        order: PaperOrder,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder:
        """Close an open testnet position with a reduce-only MARKET order.

        Args:
            order: The tracked open order to close.
            exit_price: Reference exit price. The exchange fill price is used
                when Binance reports one.
            status: Terminal status to record.
            exit_at: Optional exit timestamp.

        Returns:
            The closed order.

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
            raise ValueError(
                "exit_price must be a finite, strictly positive number."
            )

        tracked = self._open[order.order_id]
        pending_close = self._pending_close.get(tracked.order_id)
        if pending_close is not None:
            return self._resolve_pending_close(
                tracked, pending_close, status, exit_at, exit_price
            )

        self._open.pop(tracked.order_id)
        try:
            filters = self._filters_for(tracked.symbol)
            quantity = filters.quantize_quantity(
                tracked.quantity, reference_price=exit_price
            )

            close_id = self._close_client_order_id(
                tracked, quantity, status, exit_price
            )
            if close_id in self._submissions:
                raise ValueError(
                    "A close order with this client order id was already submitted."
                )

            side = (
                "LONG"
                if tracked.side == PaperOrderSide.LONG
                else "SHORT"
            )
            request = self._market_order_request(
                symbol=tracked.symbol,
                side=_EXIT_SIDE[side],
                quantity_text=format_decimal(quantity),
                client_order_id=close_id,
                long_position=(side == "LONG"),
                closing=True,
            )

            self._submissions[close_id] = _STATE_SUBMITTING
            try:
                exchange_order = self._client.submit_market_order(request)
            except OrderRejectedError:
                self._submissions[close_id] = _STATE_REJECTED
                raise
            except OrderOutcomeUnknownError:
                self._submissions[close_id] = _STATE_UNKNOWN
                self._pending_close[tracked.order_id] = close_id
                raise

            fill_price = float(exchange_order.avg_price)
            tracked.record_exit(
                fill_price if fill_price > 0 else float(exit_price),
                status,
                exit_at or _format_ms(exchange_order.time_ms),
            )
            tracked.notes.append(
                f"closed_by_testnet_order={exchange_order.order_id}"
            )
            self._closed.append(tracked)
            self._submissions[close_id] = _STATE_ACCEPTED
            return tracked
        except Exception:
            # Any failure leaves the position tracked and open; never invent
            # a close for an unconfirmed exchange order.
            self._open.setdefault(tracked.order_id, tracked)
            raise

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
        confirms a fill, no second close order is sent for this position.

        Raises:
            OrderOutcomeUnknownError: When the earlier close still cannot be
                confirmed. The position stays open locally.
        """
        result = self._safe_reconcile(tracked.symbol, client_order_id)
        exchange_order = result.order if result is not None else None
        if exchange_order is None or exchange_order.executed_qty <= 0:
            raise OrderOutcomeUnknownError(
                "A previous close outcome is still unknown; reconcile by "
                "client order id before any further submission.",
                client_order_id=client_order_id,
            )

        fill_price = float(exchange_order.avg_price)
        tracked.record_exit(
            fill_price if fill_price > 0 else float(exit_price),
            status,
            exit_at or _format_ms(exchange_order.time_ms),
        )
        tracked.notes.append(
            f"closed_by_testnet_order={exchange_order.order_id}"
        )
        self._open.pop(tracked.order_id, None)
        self._closed.append(tracked)
        self._pending_close.pop(tracked.order_id, None)
        self._submissions[client_order_id] = _STATE_ACCEPTED
        return tracked

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile_positions(self) -> ReconciliationReport:
        """Compare tracked orders with the exchange's current positions.

        Local records with no exchange position are closed as
        ``CLOSED_BY_MARKET`` at their last recorded mark (or entry price when
        no mark exists). Exchange positions the bot does not track are
        reported, never adopted automatically.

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

        matched: list[str] = []
        closed_locally: list[str] = []
        mismatches: list[str] = []

        for order_id, order in list(self._open.items()):
            position = self._position_for(order, live)
            if position is None:
                price = float(order.mark_price or order.entry_price)
                order.record_exit(price, PaperOrderStatus.CLOSED_BY_MARKET)
                order.notes.append("reconciled: no exchange position")
                self._open.pop(order_id, None)
                self._closed.append(order)
                closed_locally.append(order_id)
                continue

            matched.append(order_id)
            if (
                abs(abs(float(position.position_amt)) - abs(float(order.quantity)))
                > 1e-9
            ):
                mismatches.append(order_id)

        tracked_keys = {
            self._position_key(order) for order in self._open.values()
        }
        untracked = tuple(
            position
            for key, position in live.items()
            if key not in tracked_keys
        )

        return ReconciliationReport(
            matched=tuple(matched),
            closed_locally=tuple(closed_locally),
            quantity_mismatches=tuple(mismatches),
            untracked_positions=untracked,
        )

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
        return f"MTB-CLOSE-{digest}"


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

    return BinanceFuturesTestnetBackend(client, quote_asset=quote_asset)
```

## `trader/exchange/binance_futures.py`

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

## `trader/exchange/auth.py`

```python
"""Testnet credentials and Binance request signing.

Credentials come only from dedicated environment variables:

    BINANCE_TESTNET_API_KEY
    BINANCE_TESTNET_API_SECRET

The existing ``BINANCE_API_KEY`` / ``BINANCE_API_SECRET`` settings are *not*
used here. Keeping testnet keys separate prevents a production key from
being sent to the testnet by accident (and vice versa).

Signed requests follow the Binance USDⓈ-M Futures specification: the query
string is percent-encoded (RFC 3986), signed with HMAC SHA256 using the API
secret as the key, and the lowercase hex signature is appended last.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import quote, urlencode

from trader.exchange.errors import ExchangeConfigurationError

ENV_API_KEY = "BINANCE_TESTNET_API_KEY"
ENV_API_SECRET = "BINANCE_TESTNET_API_SECRET"

_REDACTED = "***"
_PUBLIC_PARAMS = frozenset({"signature"})


def encode_params(params: Mapping[str, object]) -> str:
    """Return a deterministic, RFC 3986 percent-encoded query string.

    Parameters are sorted by name so the exact same query string is used
    for both signing and transmission.

    Args:
        params: Query or body parameters.

    Returns:
        The encoded query string.
    """
    items = [(str(key), str(value)) for key, value in params.items()]
    return urlencode(sorted(items), quote_via=quote, safe="")


def sign_params(secret: str, params: Mapping[str, object]) -> str:
    """Return the HMAC SHA256 hex signature for ``params``.

    Args:
        secret: The API secret. Used as the HMAC key, never transmitted.
        params: Parameters to sign (without ``signature``).

    Returns:
        The lowercase hex signature.

    Raises:
        ExchangeConfigurationError: When the secret is empty.
    """
    if not secret:
        raise ExchangeConfigurationError("An API secret is required for signing.")
    payload = encode_params(params)
    return hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _looks_secret(value: str) -> bool:
    """Return True for values that must never appear in an error message."""
    return bool(value) and value not in _PUBLIC_PARAMS


@dataclass(frozen=True)
class BinanceCredentials:
    """A Binance Futures testnet API key / secret pair.

    The dataclass' repr and str are redacted, so an accidental log line or
    exception message cannot expose the key or the secret.

    Attributes:
        api_key: The testnet API key (sent in the ``X-MBX-APIKEY`` header).
        api_secret: The testnet API secret (used only for signing).
    """

    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)

    def __post_init__(self) -> None:
        key = (self.api_key or "").strip()
        secret = (self.api_secret or "").strip()
        if not key or not secret:
            raise ExchangeConfigurationError(
                f"{ENV_API_KEY} and {ENV_API_SECRET} must both be set to use "
                "Binance Futures testnet execution."
            )
        object.__setattr__(self, "api_key", key)
        object.__setattr__(self, "api_secret", secret)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BinanceCredentials:
        """Build credentials from the environment.

        Args:
            env: Optional mapping to read instead of ``os.environ``.

        Returns:
            The configured credentials.

        Raises:
            ExchangeConfigurationError: When either variable is missing.
        """
        source = os.environ if env is None else env
        return cls(
            api_key=source.get(ENV_API_KEY, ""),
            api_secret=source.get(ENV_API_SECRET, ""),
        )

    def headers(self) -> dict[str, str]:
        """Return the authentication header for signed/public requests."""
        return {"X-MBX-APIKEY": self.api_key}

    def redact(self, message: str) -> str:
        """Remove this key and secret from ``message``.

        Args:
            message: A message that may echo request data.

        Returns:
            The message with any credential value replaced by ``***``.
        """
        safe = str(message)
        for value in (self.api_secret, self.api_key):
            if _looks_secret(value):
                safe = safe.replace(value, _REDACTED)
        return safe

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return f"BinanceCredentials(api_key={_REDACTED}, api_secret={_REDACTED})"

    def __str__(self) -> str:  # pragma: no cover - defensive
        return self.__repr__()
```

## `trader/exchange/symbols.py`

```python
"""Binance USDⓈ-M Futures symbol filters and rounding.

Quantities must satisfy the symbol's LOT_SIZE / MARKET_LOT_SIZE filter and
prices must satisfy PRICE_FILTER. Rounding is always **down**, so the bot can
never accidentally increase position size; a value that becomes zero or
falls below the exchange minimum is rejected instead of rounded up.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Mapping

from trader.exchange.errors import ExchangeAPIError, PrecisionError


def to_decimal(value: object, field_name: str) -> Decimal:
    """Convert an exchange value to a finite ``Decimal``.

    Args:
        value: A string, int or Decimal returned by Binance.
        field_name: Field name used in the error message.

    Returns:
        The parsed decimal.

    Raises:
        ExchangeAPIError: When the value is missing, malformed or not finite.
    """
    if isinstance(value, bool) or value is None:
        raise ExchangeAPIError(f"Exchange response field {field_name!r} is missing.")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ExchangeAPIError(
            f"Exchange response field {field_name!r} is not a number."
        ) from None
    if not parsed.is_finite():
        raise ExchangeAPIError(
            f"Exchange response field {field_name!r} is not finite."
        )
    return parsed


def _filter_of_type(filters: list[Mapping], filter_type: str) -> Mapping | None:
    """Return the first filter of ``filter_type`` from an ``exchangeInfo`` list."""
    for entry in filters:
        if str(entry.get("filterType", "")) == filter_type:
            return entry
    return None


def _decimal_or_none(value: object) -> Decimal | None:
    """Parse an optional decimal, returning None when absent or unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def quantize_down(value: Decimal, step: Decimal) -> Decimal:
    """Round ``value`` down to a multiple of ``step``.

    Args:
        value: The value to round.
        step: The exchange tick/step size. A non-positive step means the
            filter disables that rule, so the value is returned unchanged.

    Returns:
        The rounded value, expressed with the step's exponent.
    """
    if step <= 0:
        return value
    steps = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return (steps * step).quantize(step)


@dataclass(frozen=True)
class SymbolFilters:
    """The trading rules for one Binance Futures symbol.

    Attributes:
        symbol: Exchange symbol, e.g. ``BTCUSDT``.
        tick_size: PRICE_FILTER tick size.
        step_size: LOT_SIZE step.
        min_qty: LOT_SIZE minimum quantity.
        max_qty: LOT_SIZE maximum quantity.
        min_notional: MIN_NOTIONAL minimum notional (0 when absent).
        market_step_size: MARKET_LOT_SIZE step, when the symbol defines one.
        market_min_qty: MARKET_LOT_SIZE minimum, when defined.
        market_max_qty: MARKET_LOT_SIZE maximum, when defined.
    """

    symbol: str
    tick_size: Decimal
    step_size: Decimal
    min_qty: Decimal
    max_qty: Decimal
    min_notional: Decimal = Decimal(0)
    market_step_size: Decimal | None = None
    market_min_qty: Decimal | None = None
    market_max_qty: Decimal | None = None

    # -- derived limits for MARKET orders --------------------------------

    @property
    def effective_step_size(self) -> Decimal:
        """The step size a MARKET order must satisfy."""
        return self.market_step_size or self.step_size

    @property
    def effective_min_qty(self) -> Decimal:
        """The minimum quantity a MARKET order must satisfy."""
        if self.market_min_qty is not None:
            return self.market_min_qty
        return self.min_qty

    @property
    def effective_max_qty(self) -> Decimal:
        """The maximum quantity a MARKET order must satisfy."""
        if self.market_max_qty is not None:
            return self.market_max_qty
        return self.max_qty

    def quantize_quantity(
        self, quantity: object, *, reference_price: object | None = None
    ) -> Decimal:
        """Round a quantity down and validate it against the filters.

        Args:
            quantity: The requested quantity.
            reference_price: Optional price used for the MIN_NOTIONAL check.

        Returns:
            The tradeable quantity, rounded down to the step size.

        Raises:
            PrecisionError: When the quantity is unusable, below the minimum,
                above the maximum, or below the minimum notional.
        """
        value = to_decimal(quantity, "quantity")
        if value <= 0:
            raise PrecisionError(
                f"{self.symbol}: quantity must be greater than 0."
            )

        rounded = quantize_down(value, self.effective_step_size)
        if rounded <= 0:
            raise PrecisionError(
                f"{self.symbol}: quantity {value} rounds down to 0 at step "
                f"{self.effective_step_size}."
            )

        minimum = self.effective_min_qty
        if minimum > 0 and rounded < minimum:
            raise PrecisionError(
                f"{self.symbol}: quantity {rounded} is below the minimum "
                f"{minimum}."
            )

        maximum = self.effective_max_qty
        if maximum > 0 and rounded > maximum:
            raise PrecisionError(
                f"{self.symbol}: quantity {rounded} exceeds the maximum "
                f"{maximum}."
            )

        if reference_price is not None and self.min_notional > 0:
            price = to_decimal(reference_price, "price")
            if price > 0 and rounded * price < self.min_notional:
                raise PrecisionError(
                    f"{self.symbol}: order notional {rounded * price} is below "
                    f"the minimum {self.min_notional}."
                )

        return rounded

    def quantize_price(self, price: object) -> Decimal:
        """Round a price down to the tick size and validate the bounds.

        Args:
            price: The requested price.

        Returns:
            The tradeable price.

        Raises:
            PrecisionError: When the price is not a usable positive number.
        """
        value = to_decimal(price, "price")
        if value <= 0:
            raise PrecisionError(f"{self.symbol}: price must be greater than 0.")
        rounded = quantize_down(value, self.tick_size)
        if rounded <= 0:
            raise PrecisionError(
                f"{self.symbol}: price {value} rounds down to 0 at tick "
                f"{self.tick_size}."
            )
        return rounded

    @classmethod
    def from_symbol_info(cls, info: Mapping) -> SymbolFilters:
        """Build filters from one ``exchangeInfo.symbols`` entry.

        Args:
            info: A symbol object from ``GET /fapi/v1/exchangeInfo``.

        Returns:
            The parsed filters.

        Raises:
            ExchangeAPIError: When the symbol or required filters are missing.
        """
        symbol = str(info.get("symbol") or "").strip().upper()
        if not symbol:
            raise ExchangeAPIError("exchangeInfo entry has no symbol.")

        filters = info.get("filters") or []
        if not isinstance(filters, list):
            raise ExchangeAPIError(f"{symbol}: exchangeInfo filters are malformed.")

        price_filter = _filter_of_type(filters, "PRICE_FILTER") or {}
        lot_size = _filter_of_type(filters, "LOT_SIZE") or {}
        market_lot = _filter_of_type(filters, "MARKET_LOT_SIZE") or {}
        min_notional_filter = _filter_of_type(filters, "MIN_NOTIONAL") or {}

        tick_size = _decimal_or_none(price_filter.get("tickSize")) or Decimal(0)
        step_size = _decimal_or_none(lot_size.get("stepSize")) or Decimal(0)
        min_qty = _decimal_or_none(lot_size.get("minQty")) or Decimal(0)
        max_qty = _decimal_or_none(lot_size.get("maxQty")) or Decimal(0)

        if step_size <= 0 or tick_size <= 0:
            raise ExchangeAPIError(
                f"{symbol}: exchangeInfo is missing a usable PRICE_FILTER or "
                "LOT_SIZE filter."
            )

        return cls(
            symbol=symbol,
            tick_size=tick_size,
            step_size=step_size,
            min_qty=min_qty,
            max_qty=max_qty,
            min_notional=(
                _decimal_or_none(min_notional_filter.get("notional")) or Decimal(0)
            ),
            market_step_size=_decimal_or_none(market_lot.get("stepSize")),
            market_min_qty=_decimal_or_none(market_lot.get("minQty")),
            market_max_qty=_decimal_or_none(market_lot.get("maxQty")),
        )


def parse_symbol_filters(exchange_info: Mapping, symbol: str) -> SymbolFilters:
    """Extract the filters for ``symbol`` from an ``exchangeInfo`` response.

    Args:
        exchange_info: The full ``GET /fapi/v1/exchangeInfo`` payload.
        symbol: The exchange symbol to look up (case-insensitive).

    Returns:
        The symbol's filters.

    Raises:
        ExchangeAPIError: When the symbol is not listed or filters are broken.
    """
    wanted = (symbol or "").strip().upper()
    if not wanted:
        raise ExchangeAPIError("A symbol is required to read exchange filters.")

    symbols = exchange_info.get("symbols") if isinstance(exchange_info, Mapping) else None
    if not isinstance(symbols, list):
        raise ExchangeAPIError("exchangeInfo response has no symbols list.")

    for entry in symbols:
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("symbol", "")).strip().upper() == wanted:
            return SymbolFilters.from_symbol_info(entry)

    raise ExchangeAPIError(f"Symbol {wanted} is not listed on the exchange.")


def format_decimal(value: Decimal) -> str:
    """Return a plain (non-scientific) string for an exchange quantity/price."""
    return format(value.normalize(), "f")
```

## `config/settings.py`

```python
"""
MuzanTradeBot - Configuration Settings
Loads environment variables securely using python-dotenv.
"""

import math
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load .env file from project root
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))


#: Environment variables that could not be parsed. The variable name is
#: recorded rather than raised: importing the module must stay safe, and
#: ``validate_settings`` turns each entry into a startup error that names
#: the variable.
_INVALID_ENV_VALUES: dict[str, str] = {}

# Conservative portfolio-limit defaults, used only when the matching
# environment variable is unset or blank. They are derived from
# ACCOUNT_BALANCE so a smaller paper account gets proportionally smaller
# dollar limits. An explicit "0" still disables a limit.
_DEFAULT_PORTFOLIO_RISK_PERCENT = 6.0
_DEFAULT_PORTFOLIO_DAILY_LOSS_PERCENT = 3.0
# One default-sized trade risks 2% and uses about 100% of equity as
# notional, so the exposure defaults must leave room for the position
# count they accompany (per-symbol 1, portfolio 3).
_DEFAULT_PORTFOLIO_EXPOSURE_PERCENT = 300.0
_DEFAULT_PORTFOLIO_SYMBOL_EXPOSURE_PERCENT = 200.0
_DEFAULT_PORTFOLIO_MAX_OPEN_POSITIONS = 3
_DEFAULT_PORTFOLIO_MAX_POSITIONS_PER_SYMBOL = 1


def _raw_env(name: str) -> str | None:
    """Return the stripped environment value, or None when unset/blank.

    A blank value (``VAR=`` in ``.env``) is treated as unset so it falls
    back to the conservative default instead of an accidental zero.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _record_invalid(name: str, reason: str) -> None:
    """Remember an unparseable environment value for startup validation."""
    _INVALID_ENV_VALUES.setdefault(name, reason)


def _env_float(name: str, default: float, *, strict: bool = False) -> float:
    """Read a float from the environment, falling back to ``default``.

    With ``strict=True`` an unusable value is recorded so startup
    validation can block the bot and name the variable. Without it the
    old lenient fallback is preserved for settings that are not risk
    limits.
    """
    raw = _raw_env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        if strict:
            _record_invalid(name, "must be a valid number")
        return default
    if strict and not math.isfinite(value):
        _record_invalid(name, "must be a finite number")
    return value


def _env_int(name: str, default: int, *, strict: bool = False) -> int:
    """Read an int from the environment, falling back to ``default``.

    With ``strict=True`` an unusable value is recorded so startup
    validation can block the bot and name the variable. Without it the
    old lenient fallback is preserved for settings that are not risk
    limits.
    """
    raw = _raw_env(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        if strict:
            _record_invalid(name, "must be a whole number")
        return default
    return value


class Settings:
    """Central settings loaded from environment variables."""

    # Telegram
    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")

    # Telegram access control (Milestone M-A)
    # Comma-separated Telegram user ids and/or chat ids allowed to use
    # the bot. Empty (the default) authorizes nobody: the bot answers
    # unauthorized updates with a denial notice instead of account data.
    TELEGRAM_ALLOWED_CHAT_IDS: str = os.getenv(
        "TELEGRAM_ALLOWED_CHAT_IDS", ""
    )

    # Binance
    BINANCE_API_KEY: str = os.getenv("BINANCE_API_KEY", "")
    BINANCE_API_SECRET: str = os.getenv("BINANCE_API_SECRET", "")

    # Binance USDⓈ-M Futures TESTNET (Task 35)
    # Dedicated testnet credentials. They are intentionally separate from
    # BINANCE_API_KEY / BINANCE_API_SECRET so a production key can never be
    # sent to the testnet (or a testnet key to production). Only the
    # exchange layer reads these, and only when EXECUTION_MODE=TESTNET.
    BINANCE_TESTNET_API_KEY: str = os.getenv("BINANCE_TESTNET_API_KEY", "")
    BINANCE_TESTNET_API_SECRET: str = os.getenv(
        "BINANCE_TESTNET_API_SECRET", ""
    )

    # Bybit
    BYBIT_API_KEY: str = os.getenv("BYBIT_API_KEY", "")
    BYBIT_API_SECRET: str = os.getenv("BYBIT_API_SECRET", "")

    # Kraken
    KRAKEN_API_KEY: str = os.getenv("KRAKEN_API_KEY", "")
    KRAKEN_API_SECRET: str = os.getenv("KRAKEN_API_SECRET", "")

    # Bot Modes
    GUARDIAN_MODE: bool = os.getenv("GUARDIAN_MODE", "true").lower() in ("true", "1", "yes")

    # Execution mode (Sprint 10.2)
    # Determines which execution backend is active. PAPER is the safe
    # default and the only supported mode for now. The mode is explicit
    # and validated: an unrecognized value is treated as an unsafe config
    # and must not enable live execution.
    EXECUTION_MODE: str = os.getenv("EXECUTION_MODE", "PAPER").strip().upper()

    # Risk Profile (Guardian Mode parameters)
    # These are the inputs every portfolio limit and every position is
    # sized from, so they are parsed strictly: unset/blank keeps the
    # documented default, while a malformed or non-finite value is
    # recorded and blocks startup by name instead of silently reverting
    # to a default that would rescale the whole risk budget.
    ACCOUNT_BALANCE: float = _env_float("ACCOUNT_BALANCE", 1000.0, strict=True)
    RISK_PERCENT: float = _env_float("RISK_PERCENT", 2.0, strict=True)
    STOP_LOSS_PERCENT: float = _env_float("STOP_LOSS_PERCENT", 2.0, strict=True)
    TAKE_PROFIT_PERCENT: float = _env_float(
        "TAKE_PROFIT_PERCENT", 4.0, strict=True
    )

    # Portfolio Risk Manager (Sprint 7A)
    # Maximum total dollar risk across all open paper positions.
    # Unset/blank defaults to 6% of ACCOUNT_BALANCE; an explicit 0
    # disables the gate and a malformed value blocks startup.
    PORTFOLIO_RISK_LIMIT: float = _env_float(
        "PORTFOLIO_RISK_LIMIT",
        round(ACCOUNT_BALANCE * _DEFAULT_PORTFOLIO_RISK_PERCENT / 100, 2),
        strict=True,
    )

    # Portfolio Exposure Limit (Sprint 7B)
    # Maximum total notional exposure (entry_price * quantity) across all
    # open paper positions. Unset/blank defaults to 300% of
    # ACCOUNT_BALANCE; an explicit 0 disables the gate.
    PORTFOLIO_EXPOSURE_LIMIT: float = _env_float(
        "PORTFOLIO_EXPOSURE_LIMIT",
        round(ACCOUNT_BALANCE * _DEFAULT_PORTFOLIO_EXPOSURE_PERCENT / 100, 2),
        strict=True,
    )

    # Correlation Risk Manager (Sprint 7C)
    # Maximum number of open paper positions allowed on a single symbol.
    # Unset/blank defaults to 1; an explicit 0 disables the rule.
    PORTFOLIO_MAX_POSITIONS_PER_SYMBOL: int = _env_int(
        "PORTFOLIO_MAX_POSITIONS_PER_SYMBOL",
        _DEFAULT_PORTFOLIO_MAX_POSITIONS_PER_SYMBOL,
        strict=True,
    )

    # Maximum total notional exposure (entry_price * quantity) allowed on a
    # single symbol across all open paper positions. Unset/blank defaults
    # to 200% of ACCOUNT_BALANCE; an explicit 0 disables the rule.
    PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL: float = _env_float(
        "PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL",
        round(
            ACCOUNT_BALANCE * _DEFAULT_PORTFOLIO_SYMBOL_EXPOSURE_PERCENT / 100,
            2,
        ),
        strict=True,
    )

    # Telegram Alerts (Sprint 9A)
    # Master switch for push notifications (paper order placed, SL/TP
    # triggered, trailing stop updates, guardian/risk-limit rejections,
    # daily loss breaker activation, max open positions reached).
    # When False, no alerts are sent anywhere.
    ALERTS_ENABLED: bool = os.getenv("ALERTS_ENABLED", "false").lower() in (
        "true", "1", "yes"
    )

    # Telegram chat id alerts are sent to. When empty, alerts are
    # disabled for this run even if ALERTS_ENABLED is true.
    TELEGRAM_ALERT_CHAT_ID: str = os.getenv("TELEGRAM_ALERT_CHAT_ID", "")

    # Daily Loss Circuit Breaker (Sprint 8A)
    # Maximum net realized loss allowed per local calendar day across
    # the whole paper account. When the day's realized PnL reaches
    # -limit, new paper trades are halted until the next day.
    # Unset/blank defaults to 3% of ACCOUNT_BALANCE; an explicit 0
    # disables the breaker.
    PORTFOLIO_DAILY_LOSS_LIMIT: float = _env_float(
        "PORTFOLIO_DAILY_LOSS_LIMIT",
        round(ACCOUNT_BALANCE * _DEFAULT_PORTFOLIO_DAILY_LOSS_PERCENT / 100, 2),
        strict=True,
    )

    # Maximum Open Portfolio Positions (Sprint 8B)
    # Maximum number of open paper positions allowed across the whole
    # paper account. When the current open position count reaches this
    # limit, new paper trades are rejected until existing positions are
    # closed. Applies to all symbols combined. Unset/blank defaults to 3;
    # an explicit 0 disables the limit.
    PORTFOLIO_MAX_OPEN_POSITIONS: int = _env_int(
        "PORTFOLIO_MAX_OPEN_POSITIONS",
        _DEFAULT_PORTFOLIO_MAX_OPEN_POSITIONS,
        strict=True,
    )

    # Background Position Monitor (Sprint 9B)
    # Interval in seconds between background monitoring cycles for open
    # paper positions. When <= 0, the background monitor is disabled.
    # The default is 45 seconds, which balances responsiveness with
    # respect for CoinGecko rate limits and Telegram polling.
    PAPER_MONITOR_INTERVAL_SECONDS: float = _env_float(
        "PAPER_MONITOR_INTERVAL_SECONDS", 45.0
    )

    # Telegram Command Rate Limiting (Sprint 10A)
    # Maximum number of Telegram commands allowed per chat in each
    # configured window. When <= 0, command rate limiting is disabled
    # entirely. This is a spam/abuse guard, not a trade execution
    # gate, so it never touches Guardian Mode or the trading flow.
    TELEGRAM_COMMAND_RATE_LIMIT_PER_WINDOW: int = _env_int(
        "TELEGRAM_COMMAND_RATE_LIMIT_PER_WINDOW", 12
    )

    # Telegram Command Rate Limiting (Sprint 10A)
    # Sliding window length in seconds for the per-chat command rate
    # limit. When <= 0, command rate limiting is disabled entirely.
    TELEGRAM_COMMAND_RATE_WINDOW_SECONDS: float = _env_float(
        "TELEGRAM_COMMAND_RATE_WINDOW_SECONDS", 10.0
    )

    PAPER_TRADING: bool = os.getenv("PAPER_TRADING", "true").lower() in ("true", "1", "yes")

    # Valid execution modes (Sprint 10.2, extended in Task 35)
    # PAPER remains the default. TESTNET is the only non-paper mode and must
    # be selected explicitly; it targets the Binance Futures testnet and is
    # never treated as live.
    _VALID_EXECUTION_MODES = ("PAPER", "TESTNET")

    # Non-live exchange testnet modes (Task 35).
    _TESTNET_EXECUTION_MODES: tuple[str, ...] = ("TESTNET",)

    # Live mode registry (Sprint 10.2)
    # Keep this table small and explicit. It is intentionally empty: no live
    # mode exists, so real-money execution stays unavailable. When a live
    # mode is introduced it must be added here, not inferred from strings.
    _LIVE_EXECUTION_MODES: tuple[str, ...] = ()

    # Runtime source of truth for paper trading (Sprint 10.2 safety check).
    # PAPER_TRADING remains the existing runtime switch. EXECUTION_MODE is the
    # newer config label. They must not contradict each other while live
    # execution is not implemented.
    @classmethod
    def execution_mode_is_safe_for_current_intent(cls) -> bool:
        """Return True when EXECUTION_MODE is consistent with PAPER_TRADING.

        This is a safety check, not a behavior change. It never enables live
        trading and it does not replace PAPER_TRADING as the runtime source of
        truth.

        Current rules:
        - PAPER_TRADING=True is allowed only with EXECUTION_MODE=PAPER, so
          the paper runtime switch can never run against a testnet backend.
        - PAPER_TRADING=False with EXECUTION_MODE=TESTNET is the explicit
          testnet configuration. It is still not a live mode.
        - PAPER_TRADING=False is not a live mode. Since no live backend
          exists, a disabled paper config is still treated as safe to start,
          as long as the execution mode itself is valid.
        - Any unrecognized EXECUTION_MODE is unsafe regardless of
          PAPER_TRADING.
        """
        if cls.EXECUTION_MODE not in cls._VALID_EXECUTION_MODES:
            return False

        if cls.PAPER_TRADING:
            # If paper trading is enabled, the only acceptable execution mode
            # is PAPER.
            return cls.EXECUTION_MODE == "PAPER"

        # PAPER_TRADING=False is currently an "off" configuration. Valid
        # modes are PAPER and TESTNET; neither enables live behavior.
        return True

    @classmethod
    def is_execution_mode_valid(cls) -> bool:
        """Return True when the configured execution mode is recognized.

        An invalid or unknown execution mode must never be treated as
        live-enabled. The only valid mode right now is PAPER.
        """
        return cls.EXECUTION_MODE in cls._VALID_EXECUTION_MODES

    @classmethod
    def is_paper_mode(cls) -> bool:
        """Return True when execution is explicitly in PAPER mode.

        This is the safe default. Any future live mode must be enabled
        explicitly and independently of this flag.
        """
        return cls.EXECUTION_MODE == "PAPER"

    @classmethod
    def is_testnet_mode(cls) -> bool:
        """Return True when execution is explicitly TESTNET mode.

        TESTNET is not live. It targets the Binance USDⓈ-M Futures testnet
        and requires dedicated testnet credentials.
        """
        return cls.EXECUTION_MODE in cls._TESTNET_EXECUTION_MODES

    @classmethod
    def is_live_mode(cls) -> bool:
        """Return True when execution is explicitly in a live mode.

        There is no live mode implemented yet, so this always returns
        False for valid configurations.
        """
        return cls.EXECUTION_MODE in cls._LIVE_EXECUTION_MODES

    @classmethod
    def is_configured(cls) -> bool:
        """Check if at least one exchange API key is set."""
        return bool(
            cls.BINANCE_API_KEY
            or cls.BINANCE_TESTNET_API_KEY
            or cls.BYBIT_API_KEY
            or cls.KRAKEN_API_KEY
        )

    @classmethod
    def summary(cls) -> str:
        """Return a safe summary (no secrets) of current settings."""
        return (
            f"Guardian Mode: {cls.GUARDIAN_MODE}\n"
            f"Paper Trading: {cls.PAPER_TRADING}\n"
            f"Execution Mode: {cls.EXECUTION_MODE}\n"
            f"Exchanges Configured: {cls.is_configured()}"
        )


# Singleton instance
settings = Settings()


# ---------------------------------------------------------------------------
# Startup configuration validation (Milestone M-A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SettingsIssue:
    """One configuration problem or visibility notice.

    Attributes:
        severity: ``"error"`` blocks startup; ``"warning"`` is shown
            but does not prevent starting.
        setting: The environment variable / setting name.
        message: A short explanation with no secret values.
    """

    severity: str
    setting: str
    message: str

    def format(self) -> str:
        """Return one printable line naming the setting."""
        return f"{self.setting}: {self.message}"


# Limits documented as "<= 0 disables". A non-positive value keeps its
# documented meaning, but 0 is the supported disable value, so a negative
# limit is reported as a configuration mistake rather than silently
# disabling a safety feature.
_LIMIT_SETTINGS = (
    "PORTFOLIO_RISK_LIMIT",
    "PORTFOLIO_EXPOSURE_LIMIT",
    "PORTFOLIO_DAILY_LOSS_LIMIT",
    "PORTFOLIO_MAX_EXPOSURE_PER_SYMBOL",
)

_COUNT_LIMIT_SETTINGS = (
    "PORTFOLIO_MAX_POSITIONS_PER_SYMBOL",
    "PORTFOLIO_MAX_OPEN_POSITIONS",
)



def _is_finite_number(value: object) -> bool:
    """Return True for a real, finite int/float (never a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_settings() -> list[SettingsIssue]:
    """Validate risk-related configuration for startup.

    Rejects values that cannot be used safely (negative limits,
    non-finite numbers, a zero risk percentage) while preserving the
    documented ``0 = disabled`` behaviour for portfolio limits.

    Returns:
        Every issue found, in a stable order. Errors block startup;
        warnings (including disabled limits) are reported so an operator
        can see that a safety feature is off.
    """
    issues: list[SettingsIssue] = []

    def error(setting: str, message: str) -> None:
        issues.append(SettingsIssue("error", setting, message))

    def warning(setting: str, message: str) -> None:
        issues.append(SettingsIssue("warning", setting, message))

    balance = settings.ACCOUNT_BALANCE
    if not _is_finite_number(balance) or balance <= 0:
        error(
            "ACCOUNT_BALANCE",
            "must be a finite number greater than 0",
        )

    risk = settings.RISK_PERCENT
    if not _is_finite_number(risk) or risk <= 0:
        error(
            "RISK_PERCENT",
            "must be a finite number greater than 0",
        )
    elif risk > 100:
        error("RISK_PERCENT", "must not exceed 100 percent per trade")

    for name in ("STOP_LOSS_PERCENT", "TAKE_PROFIT_PERCENT"):
        value = getattr(settings, name)
        if not _is_finite_number(value) or value <= 0:
            error(name, "must be a finite number greater than 0")

    for name in _LIMIT_SETTINGS:
        if name in _INVALID_ENV_VALUES:
            continue
        value = getattr(settings, name)
        if not _is_finite_number(value) or value < 0:
            error(
                name,
                "must be a finite number >= 0 (use 0 to disable)",
            )
        elif value == 0:
            warning(name, "disabled (0); no limit is enforced")

    for name in _COUNT_LIMIT_SETTINGS:
        if name in _INVALID_ENV_VALUES:
            continue
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, int):
            error(name, "must be an integer >= 0 (use 0 to disable)")
        elif value < 0:
            error(name, "must be an integer >= 0 (use 0 to disable)")
        elif value == 0:
            warning(name, "disabled (0); no limit is enforced")

    # A value that could not be parsed must block startup instead of
    # silently falling back to a default: an operator who mistypes a
    # limit should not run with a limit they did not intend.
    for name, reason in _INVALID_ENV_VALUES.items():
        error(name, f"{reason}; fix or remove the value in .env")

    all_limits = _LIMIT_SETTINGS + _COUNT_LIMIT_SETTINGS
    if not any(
        name in _INVALID_ENV_VALUES for name in all_limits
    ) and all(getattr(settings, name) == 0 for name in all_limits):
        warning(
            "PORTFOLIO_LIMITS",
            "all portfolio limits are disabled (0); Guardian Mode has no "
            "portfolio backstops",
        )

    interval = settings.PAPER_MONITOR_INTERVAL_SECONDS
    if not _is_finite_number(interval):
        error(
            "PAPER_MONITOR_INTERVAL_SECONDS",
            "must be a finite number of seconds",
        )
    elif interval <= 0:
        warning(
            "PAPER_MONITOR_INTERVAL_SECONDS",
            "disabled (<= 0); open positions are not monitored in "
            "the background",
        )

    rate_window = settings.TELEGRAM_COMMAND_RATE_WINDOW_SECONDS
    if not _is_finite_number(rate_window):
        error(
            "TELEGRAM_COMMAND_RATE_WINDOW_SECONDS",
            "must be a finite number of seconds",
        )

    # EXECUTION_MODE is validated separately by the existing startup
    # safety check in main.py (Sprint 10.2); it is not a risk number and
    # is deliberately left out of this validator.

    return issues


def settings_errors(
    issues: list[SettingsIssue] | None = None,
) -> list[SettingsIssue]:
    """Return only the startup-blocking issues."""
    if issues is None:
        issues = validate_settings()
    return [issue for issue in issues if issue.severity == "error"]```

## Complete `git diff`

```diff
diff --git a/.env.example b/.env.example
index 70b30a9..348626c 100644
--- a/.env.example
+++ b/.env.example
@@ -9,12 +9,22 @@
 #   TELEGRAM_ALLOWED_CHAT_IDS - authorized ids; empty locks the bot
 #     (see the Milestone M-A block below).
 #
-# Execution mode: PAPER is the only valid value. Startup refuses to run
-# with an unrecognized mode or with PAPER_TRADING=true and a non-PAPER
-# mode.
+# Execution mode: PAPER is the default and the only mode used by the
+# Telegram flow. TESTNET must be selected explicitly and targets the
+# Binance USDⓈ-M Futures testnet; it also requires PAPER_TRADING=false.
+# Real-money LIVE execution is not available. Startup refuses to run with
+# an unrecognized mode or with PAPER_TRADING=true and a non-PAPER mode.
 EXECUTION_MODE=PAPER
 PAPER_TRADING=true
 
+# Binance USDⓈ-M Futures TESTNET credentials (Task 35).
+# Leave both empty unless EXECUTION_MODE=TESTNET. These are dedicated
+# testnet keys created at https://testnet.binancefuture.com; the
+# BINANCE_API_KEY / BINANCE_API_SECRET pair is never used for testnet
+# execution. Values are never printed; .env is git-ignored.
+BINANCE_TESTNET_API_KEY=
+BINANCE_TESTNET_API_SECRET=
+
 TELEGRAM_BOT_TOKEN=
 
 GUARDIAN_MODE=true
diff --git a/README.md b/README.md
index b846ad6..c86462a 100644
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
@@ -89,7 +94,42 @@ shown above; a malformed or non-finite value (`10O0`, `2%`, `nan`) is a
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
+Futures **testnet** only. It is an execution foundation:
+
+- Default and explicit selection: `EXECUTION_MODE=PAPER` stays the
+default. `EXECUTION_MODE=TESTNET` plus `PAPER_TRADING=false` builds the
+testnet backend through `create_testnet_backend()`.
+- Real-money LIVE is unavailable. The client rejects every base URL
+except `https://testnet.binancefuture.com`, and no leverage endpoint is
+implemented.
+- Signing: requests use HMAC SHA256 over the RFC 3986 encoded query with
+a fresh `timestamp` and `recvWindow`; the signature is appended last.
+- Orders: MARKET entry for LONG (`BUY`) and SHORT (`SELL`), reduce-only
+MARKET closes in one-way mode, explicit `positionSide` in hedge mode.
+Quantities are rounded **down** to the symbol's MARKET/LOT step size and
+checked against the minimum, maximum and minimum-notional filters.
+- Duplicate protection: a deterministic `newClientOrderId` plus a
+submission ledger. Re-submitting the same trade returns `None` without
+reaching the order endpoint. An unknown submission outcome is reconciled
+by client order id before anything else; it is never retried blindly.
+- Guardian Mode is mandatory: an unapproved trade, or a backend built
+with `guardian_mode=False`, never sends an order.
+- No exchange-side stop or take-profit order is placed, so nothing
+assumes an exchange stop is active. Stop handling stays bot-side.
+- Failures never fall back to paper or live execution; exchange errors
+surface as errors or an explicit `last_rejection` reason.
+
+Credentials come from `BINANCE_TESTNET_API_KEY` and
+`BINANCE_TESTNET_API_SECRET` (see `.env.example`). They are never
+included in logs, exceptions or Telegram messages. Automated tests use a
+fake HTTP transport and need no credentials or network access.
 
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
index e205e57..5f01ab2 100644
--- a/main.py
+++ b/main.py
@@ -48,10 +48,20 @@ def main():
         print("\n[ERROR] Execution mode configuration is not safe to start.")
         print(f"  EXECUTION_MODE: {settings.EXECUTION_MODE}")
         print(f"  PAPER_TRADING: {settings.PAPER_TRADING}")
-        print("  Valid modes: PAPER")
+        print("  Valid modes: PAPER, TESTNET (TESTNET requires PAPER_TRADING=false)")
         print("  Fix EXECUTION_MODE in your .env file (default is PAPER).")
         sys.exit(1)
 
+    if settings.is_testnet_mode():
+        # TESTNET enables the Binance Futures testnet execution layer. The
+        # Telegram analysis flow is not wired to it yet, so this notice states
+        # plainly that the bot's own flow still runs paper trading.
+        print(
+            "[INFO] EXECUTION_MODE=TESTNET: Binance USDⓈ-M Futures testnet "
+            "execution is available through the exchange layer; the Telegram "
+            "flow still runs paper trading."
+        )
+
     # Validate Telegram token
     if not settings.TELEGRAM_BOT_TOKEN:
         print("\n[ERROR] TELEGRAM_BOT_TOKEN is not set.")
```

## `git status --short`

```
 M .env.example
 M README.md
 M config/settings.py
 M main.py
?? tests/test_binance_exchange_auth.py
?? tests/test_binance_futures_backend.py
?? tests/test_binance_futures_client.py
?? tests/test_exchange_mode_selection.py
?? trader/exchange/
```

## Full test suite (current worktree)

```
........................................................................ [ 91%]
........................................................................ [ 94%]
........................................................................ [ 98%]
..........................................                               [100%]
2274 passed in 5.95s
exit status: 0
```
