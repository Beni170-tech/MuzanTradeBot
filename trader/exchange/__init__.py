"""Binance USDⓈ-M Futures **testnet** execution layer.

This package is deliberately separate from paper trading, strategy and
Telegram code. It provides:

- :mod:`trader.exchange.auth` — testnet credentials and HMAC SHA256 signing.
- :mod:`trader.exchange.transport` — a small stdlib HTTP transport.
- :mod:`trader.exchange.symbols` — exchange symbol filters and rounding.
- :mod:`trader.exchange.binance_futures` — the testnet REST client.
- :mod:`trader.exchange.backend` — an ``ExecutionBackend`` adapter.

Only the Binance Futures TESTNET host is reachable. The client refuses any
other base URL, and no leverage-changing endpoint is implemented.
"""

from trader.exchange.auth import BinanceCredentials, sign_params
from trader.exchange.backend import (
    BinanceFuturesTestnetBackend,
    create_testnet_backend,
    select_execution_mode,
)
from trader.exchange.binance_futures import (
    TESTNET_BASE_URL,
    BinanceFuturesTestnetClient,
)
from trader.exchange.errors import (
    ExchangeAPIError,
    ExchangeAuthError,
    ExchangeConfigurationError,
    ExchangeError,
    ExchangeRateLimitError,
    ExchangeTimeoutError,
    ExchangeTransportError,
    LiveExecutionForbiddenError,
    OrderNotFoundError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
    PrecisionError,
)
from trader.exchange.models import (
    BalanceInfo,
    ExchangeOrder,
    MarketOrderRequest,
    OrderFill,
    PositionInfo,
    ReconciliationResult,
)
from trader.exchange.symbols import SymbolFilters, parse_symbol_filters

__all__ = [
    "TESTNET_BASE_URL",
    "BalanceInfo",
    "BinanceCredentials",
    "BinanceFuturesTestnetBackend",
    "BinanceFuturesTestnetClient",
    "ExchangeAPIError",
    "ExchangeAuthError",
    "ExchangeConfigurationError",
    "ExchangeError",
    "ExchangeOrder",
    "ExchangeRateLimitError",
    "ExchangeTimeoutError",
    "ExchangeTransportError",
    "LiveExecutionForbiddenError",
    "MarketOrderRequest",
    "OrderFill",
    "OrderNotFoundError",
    "OrderOutcomeUnknownError",
    "OrderRejectedError",
    "PositionInfo",
    "PrecisionError",
    "ReconciliationResult",
    "SymbolFilters",
    "create_testnet_backend",
    "parse_symbol_filters",
    "select_execution_mode",
    "sign_params",
]
