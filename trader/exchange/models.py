"""Value objects for the Binance USDⓈ-M Futures testnet integration.

Every type here is a frozen, exchange-shaped record. None of them place,
close, persist or notify anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping

from trader.exchange.symbols import to_decimal

#: Order statuses that mean the order can still fill.
OPEN_ORDER_STATUSES = frozenset({"NEW", "PARTIALLY_FILLED"})

#: Order statuses that are final.
#:
#: ``TRIGGERED`` and ``FINISHED`` are Algo Service statuses: a conditional
#: order that triggered has become a regular order, and one that finished can
#: no longer fire. Both are terminal for the *conditional* order record.
TERMINAL_ORDER_STATUSES = frozenset(
    {
        "FILLED",
        "CANCELED",
        "EXPIRED",
        "EXPIRED_IN_MATCH",
        "REJECTED",
        "TRIGGERED",
        "FINISHED",
    }
)

#: Valid values for the exchange ``side`` parameter.
EXCHANGE_SIDES = frozenset({"BUY", "SELL"})

#: Valid values for ``positionSide``.
POSITION_SIDES = frozenset({"BOTH", "LONG", "SHORT"})

#: Exchange-side protective order types this integration places.
PROTECTIVE_ORDER_TYPES = frozenset({"STOP_MARKET", "TAKE_PROFIT_MARKET"})

#: Working-price types accepted for a protective trigger.
WORKING_TYPES = frozenset({"MARK_PRICE", "CONTRACT_PRICE"})


def _int_or_none(value: object) -> int | None:
    """Parse an optional integer exchange timestamp/id."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class MarketOrderRequest:
    """A MARKET order ready to be signed and sent.

    Attributes:
        symbol: Exchange symbol, e.g. ``BTCUSDT``.
        side: Exchange side, ``BUY`` or ``SELL``.
        quantity: Positive quantity string, already rounded to step size.
        client_order_id: Idempotency id (``newClientOrderId``). Binance uses
            it to reject a duplicate submission of the same order.
        position_side: ``LONG`` / ``SHORT`` in hedge mode, ``None`` in
            one-way mode (where ``BOTH`` is implicit).
        reduce_only: Whether the order may only reduce an existing position.
            Binance forbids this parameter in hedge mode.
    """

    symbol: str
    side: str
    quantity: str
    client_order_id: str
    position_side: str | None = None
    reduce_only: bool = False

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("A market order requires a symbol.")
        if self.side not in EXCHANGE_SIDES:
            raise ValueError(f"Unsupported exchange side: {self.side!r}.")
        if self.position_side is not None and self.position_side not in POSITION_SIDES:
            raise ValueError(
                f"Unsupported position side: {self.position_side!r}."
            )
        if not self.client_order_id:
            raise ValueError("A market order requires a client order id.")
        if self.position_side in {"LONG", "SHORT"} and self.reduce_only:
            # Binance rejects reduceOnly in hedge mode.
            raise ValueError("reduceOnly cannot be sent in hedge mode.")

    def to_params(self) -> dict[str, str]:
        """Return the documented ``POST /fapi/v1/order`` body parameters."""
        params: dict[str, str] = {
            "symbol": self.symbol,
            "side": self.side,
            "type": "MARKET",
            "quantity": self.quantity,
            "newClientOrderId": self.client_order_id,
            # Return the final FILLED result for a MARKET order.
            "newOrderRespType": "RESULT",
        }
        if self.position_side is not None:
            params["positionSide"] = self.position_side
        if self.reduce_only:
            params["reduceOnly"] = "true"
        return params


@dataclass(frozen=True)
class ExchangeOrder:
    """One order as reported by Binance.

    Attributes:
        order_id: Exchange order id.
        client_order_id: The ``newClientOrderId`` sent with the order.
        symbol: Exchange symbol.
        side: ``BUY`` or ``SELL``.
        position_side: ``BOTH``, ``LONG`` or ``SHORT``.
        status: Exchange status, e.g. ``FILLED``.
        orig_qty: Requested quantity.
        executed_qty: Filled quantity.
        avg_price: Average fill price (0 while unfilled).
        time_ms: Exchange creation time in milliseconds, when present.
        order_type: Exchange order type, e.g. ``MARKET`` or ``STOP_MARKET``.
        stop_price: Trigger price for a protective order (0 when absent).
        close_position: True when the order was submitted with
            ``closePosition=true``.
    """

    order_id: int
    client_order_id: str
    symbol: str
    side: str
    position_side: str
    status: str
    orig_qty: Decimal
    executed_qty: Decimal
    avg_price: Decimal
    time_ms: int | None = None
    order_type: str = ""
    stop_price: Decimal = Decimal(0)
    close_position: bool = False

    @classmethod
    def from_api(cls, data: Mapping) -> ExchangeOrder:
        """Build an order from an order payload.

        Args:
            data: A New Order / Query Order response object.

        Returns:
            The parsed order.

        Raises:
            ExchangeAPIError: When required numeric fields are unusable.
        """
        order_id = data.get("orderId")
        if order_id is None or isinstance(order_id, bool):
            raise ValueError("Exchange order payload has no orderId.")
        return cls(
            order_id=int(order_id),
            client_order_id=str(data.get("clientOrderId") or ""),
            symbol=str(data.get("symbol") or "").upper(),
            side=str(data.get("side") or "").upper(),
            position_side=str(data.get("positionSide") or "BOTH").upper(),
            status=str(data.get("status") or "").upper(),
            orig_qty=to_decimal(data.get("origQty", "0"), "origQty"),
            executed_qty=to_decimal(data.get("executedQty", "0"), "executedQty"),
            avg_price=to_decimal(data.get("avgPrice", "0"), "avgPrice"),
            time_ms=_int_or_none(data.get("time") or data.get("updateTime")),
            order_type=str(data.get("type") or data.get("origType") or "").upper(),
            stop_price=to_decimal(data.get("stopPrice", "0"), "stopPrice"),
            close_position=bool(data.get("closePosition", False)),
        )

    @classmethod
    def from_algo_api(cls, data: Mapping) -> ExchangeOrder:
        """Build an order from an Algo Service payload.

        The Algo Service uses different field names from a regular order:
        ``algoId`` instead of ``orderId``, ``clientAlgoId`` instead of
        ``clientOrderId``, ``orderType`` instead of ``type``,
        ``triggerPrice`` instead of ``stopPrice`` and ``algoStatus`` instead
        of ``status``. Mapping them here keeps the backend's protective-order
        logic working on one order shape, so ``order_id`` always holds an
        ``algoId`` for an algo order and is only ever cancelled through the
        algo endpoint.

        Args:
            data: A New Algo Order / Query Algo Order response object.

        Returns:
            The parsed algo order.

        Raises:
            ValueError: When the payload has no ``algoId``.
        """
        algo_id = data.get("algoId")
        if algo_id is None or isinstance(algo_id, bool):
            raise ValueError("Algo order payload has no algoId.")
        return cls(
            order_id=int(algo_id),
            client_order_id=str(data.get("clientAlgoId") or ""),
            symbol=str(data.get("symbol") or "").upper(),
            side=str(data.get("side") or "").upper(),
            position_side=str(data.get("positionSide") or "BOTH").upper(),
            status=str(data.get("algoStatus") or "").upper(),
            orig_qty=to_decimal(
                data.get("quantity", data.get("origQty", "0")), "quantity"
            ),
            executed_qty=to_decimal(
                data.get("actualQty", data.get("executedQty", "0")),
                "actualQty",
            ),
            avg_price=to_decimal(
                data.get("actualPrice", data.get("avgPrice", "0")),
                "actualPrice",
            ),
            time_ms=_int_or_none(data.get("createTime") or data.get("updateTime")),
            order_type=str(data.get("orderType") or data.get("type") or "").upper(),
            stop_price=to_decimal(
                data.get("triggerPrice", data.get("stopPrice", "0")),
                "triggerPrice",
            ),
            close_position=bool(data.get("closePosition", False)),
        )

    def is_filled(self) -> bool:
        """Return True when the exchange reports the order fully filled."""
        return self.status == "FILLED"

    def is_open(self) -> bool:
        """Return True when the order can still fill."""
        return self.status in OPEN_ORDER_STATUSES

    def is_terminal(self) -> bool:
        """Return True when the order can no longer fill."""
        return self.status in TERMINAL_ORDER_STATUSES


@dataclass(frozen=True)
class ProtectiveOrderRequest:
    """A reduce-only STOP_MARKET / TAKE_PROFIT_MARKET order.

    Protective orders are always submitted with ``closePosition=true`` so
    Binance closes exactly the open position and can never open or reverse
    one. That also means the order tracks the position size automatically,
    so a partial close does not need the protective order re-placed.

    Attributes:
        symbol: Exchange symbol, e.g. ``BTCUSDT``.
        order_type: ``STOP_MARKET`` or ``TAKE_PROFIT_MARKET``.
        side: Closing side, ``BUY`` or ``SELL``.
        stop_price: Trigger price, already rounded to the tick size.
        client_order_id: Idempotency id (``newClientOrderId``).
        position_side: ``LONG`` / ``SHORT`` in hedge mode, ``None`` in
            one-way mode.
        working_type: ``MARK_PRICE`` (default) or ``CONTRACT_PRICE``.
    """

    symbol: str
    order_type: str
    side: str
    stop_price: str
    client_order_id: str
    position_side: str | None = None
    working_type: str = "MARK_PRICE"

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("A protective order requires a symbol.")
        if self.order_type not in PROTECTIVE_ORDER_TYPES:
            raise ValueError(
                f"Unsupported protective order type: {self.order_type!r}."
            )
        if self.side not in EXCHANGE_SIDES:
            raise ValueError(f"Unsupported exchange side: {self.side!r}.")
        if self.position_side is not None and self.position_side not in {
            "LONG",
            "SHORT",
        }:
            raise ValueError(
                f"Unsupported position side: {self.position_side!r}."
            )
        if self.working_type not in WORKING_TYPES:
            raise ValueError(
                f"Unsupported working type: {self.working_type!r}."
            )
        if not self.client_order_id:
            raise ValueError("A protective order requires a client order id.")
        if not self.stop_price:
            raise ValueError("A protective order requires a stop price.")

    def to_algo_params(self) -> dict[str, str]:
        """Return the documented ``POST /fapi/v1/algoOrder`` parameters.

        Conditional orders were migrated to the Algo Service on 2025-12-09;
        ``POST /fapi/v1/order`` now answers ``-4120 STOP_ORDER_SWITCH_ALGO``
        for ``STOP_MARKET`` / ``TAKE_PROFIT_MARKET``. The Algo Service names
        the trigger ``triggerPrice`` and the idempotency id ``clientAlgoId``,
        and requires ``algoType=CONDITIONAL``.
        """
        params: dict[str, str] = {
            "algoType": "CONDITIONAL",
            "symbol": self.symbol,
            "side": self.side,
            "type": self.order_type,
            "triggerPrice": self.stop_price,
            "closePosition": "true",
            "workingType": self.working_type,
            "clientAlgoId": self.client_order_id,
            "newOrderRespType": "RESULT",
        }
        if self.position_side is not None:
            params["positionSide"] = self.position_side
        return params


@dataclass(frozen=True)
class BalanceInfo:
    """One asset balance from ``GET /fapi/v2/balance``."""

    asset: str
    balance: Decimal
    available_balance: Decimal
    cross_unrealized_pnl: Decimal

    @classmethod
    def from_api(cls, data: Mapping) -> BalanceInfo:
        """Build a balance record from one API entry."""
        return cls(
            asset=str(data.get("asset") or "").upper(),
            balance=to_decimal(data.get("balance", "0"), "balance"),
            available_balance=to_decimal(
                data.get("availableBalance", "0"), "availableBalance"
            ),
            cross_unrealized_pnl=to_decimal(
                data.get("crossUnPnl", "0"), "crossUnPnl"
            ),
        )


@dataclass(frozen=True)
class PositionInfo:
    """One position from ``GET /fapi/v3/positionRisk``."""

    symbol: str
    position_side: str
    position_amt: Decimal
    entry_price: Decimal
    unrealized_pnl: Decimal
    leverage: Decimal | None = None
    mark_price: Decimal | None = None

    @classmethod
    def from_api(cls, data: Mapping) -> PositionInfo:
        """Build a position record from one API entry."""
        leverage = data.get("leverage")
        mark_price = data.get("markPrice")
        return cls(
            symbol=str(data.get("symbol") or "").upper(),
            position_side=str(data.get("positionSide") or "BOTH").upper(),
            position_amt=to_decimal(data.get("positionAmt", "0"), "positionAmt"),
            entry_price=to_decimal(data.get("entryPrice", "0"), "entryPrice"),
            unrealized_pnl=to_decimal(
                data.get("unRealizedProfit", data.get("unrealizedProfit", "0")),
                "unRealizedProfit",
            ),
            leverage=(
                to_decimal(leverage, "leverage") if leverage is not None else None
            ),
            mark_price=(
                to_decimal(mark_price, "markPrice") if mark_price is not None else None
            ),
        )

    def is_flat(self) -> bool:
        """Return True when the position has no quantity."""
        return self.position_amt == 0


@dataclass(frozen=True)
class OrderFill:
    """One execution fill from ``GET /fapi/v1/userTrades``."""

    trade_id: int
    order_id: int
    symbol: str
    side: str
    position_side: str
    price: Decimal
    qty: Decimal
    commission: Decimal
    commission_asset: str
    realized_pnl: Decimal

    @classmethod
    def from_api(cls, data: Mapping) -> OrderFill:
        """Build a fill record from one API entry."""
        return cls(
            trade_id=int(data.get("id") or 0),
            order_id=int(data.get("orderId") or 0),
            symbol=str(data.get("symbol") or "").upper(),
            side=str(data.get("side") or "").upper(),
            position_side=str(data.get("positionSide") or "BOTH").upper(),
            price=to_decimal(data.get("price", "0"), "price"),
            qty=to_decimal(data.get("qty", "0"), "qty"),
            commission=to_decimal(data.get("commission", "0"), "commission"),
            commission_asset=str(data.get("commissionAsset") or ""),
            realized_pnl=to_decimal(data.get("realizedPnl", "0"), "realizedPnl"),
        )


@dataclass(frozen=True)
class ReconciliationResult:
    """The outcome of looking up a submitted order by client order id.

    Attributes:
        found: False when Binance reports that the order does not exist.
        order: The exchange order when found.
        position: The matching position when one exists and is non-zero.
    """

    found: bool
    order: ExchangeOrder | None = None
    position: PositionInfo | None = None
