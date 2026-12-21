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
