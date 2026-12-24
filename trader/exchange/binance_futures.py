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
    GET  /fapi/v1/allOrders                 (signed)
    GET  /fapi/v1/openOrders                (signed)
    GET  /fapi/v1/userTrades                (signed)
    POST /fapi/v1/order                     (signed)
    DELETE /fapi/v1/order                   (signed)
    DELETE /fapi/v1/allOpenOrders           (signed)
    POST /fapi/v1/algoOrder                 (signed, conditional orders)
    GET /fapi/v1/algoOrder                  (signed, conditional orders)
    DELETE /fapi/v1/algoOrder               (signed, conditional orders)
    GET /fapi/v1/openAlgoOrders             (signed, conditional orders)
    GET /fapi/v1/allAlgoOrders              (signed, conditional orders)
    DELETE /fapi/v1/algoOpenOrders          (signed, conditional orders)

``STOP_MARKET`` and ``TAKE_PROFIT_MARKET`` are conditional orders. Since the
Binance Algo Service migration (effective 2025-12-09) they must be placed,
queried and cancelled through the ``algoOrder`` endpoints; ``POST
/fapi/v1/order`` answers ``-4120 STOP_ORDER_SWITCH_ALGO`` for those types.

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
from typing import Any, Callable, Mapping, TypeVar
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

#: Binance codes that mean "the exchange has no such order".
#:
#: ``-2013`` is "order does not exist". ``-2011`` ("unknown order sent") is
#: the same answer for a cancel or a lookup, and reporting it as a generic
#: API error would leave an already-gone protective leg unresolved forever.
#: Both are surfaced as :class:`OrderNotFoundError`, which callers only ever
#: treat as absence after consulting the order history.
_ORDER_NOT_FOUND_CODES = frozenset({-2011, -2013})

_MAX_RECV_WINDOW_MS = 60_000

_RecordT = TypeVar("_RecordT")


def _parse_record(
    payload: Any,
    parser: Callable[[Mapping[str, Any]], _RecordT],
    description: str,
) -> _RecordT:
    """Parse one exchange object, normalizing malformed data as transport errors."""
    if not isinstance(payload, Mapping):
        raise ExchangeTransportError(f"The testnet returned no {description}.")
    try:
        return parser(payload)
    except (ExchangeAPIError, TypeError, ValueError) as exc:
        raise ExchangeTransportError(
            f"The testnet returned an unreadable {description}."
        ) from exc


def _parse_entries(
    payload: Any,
    parser: Callable[[Mapping[str, Any]], _RecordT],
    description: str,
) -> list[_RecordT]:
    """Parse every entry in an exchange list, rejecting malformed entries."""
    if not isinstance(payload, list):
        raise ExchangeTransportError(f"The testnet returned no {description}.")
    entries: list[_RecordT] = []
    for entry in payload:
        if not isinstance(entry, Mapping):
            raise ExchangeTransportError(
                f"The testnet returned an unreadable {description} entry."
            )
        try:
            entries.append(parser(entry))
        except (ExchangeAPIError, TypeError, ValueError) as exc:
            raise ExchangeTransportError(
                f"The testnet returned an unreadable {description} entry."
            ) from exc
    return entries


def _positive_id(value: Any) -> int | None:
    """Return a positive integer id from an exchange payload field."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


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
    try:
        port = parsed.port
    except ValueError as exc:
        raise ExchangeConfigurationError(
            "The exchange base URL is malformed."
        ) from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname.lower() != _TESTNET_HOST
        or port is not None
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
        if code in _ORDER_NOT_FOUND_CODES:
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
        server_time = payload["serverTime"]
        if isinstance(server_time, bool) or not isinstance(server_time, int):
            raise ExchangeTransportError(
                "The Binance Futures testnet returned an unreadable server time."
            )
        return server_time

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
        return _parse_entries(payload, BalanceInfo.from_api, "balance data")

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
        dual_side_position = payload["dualSidePosition"]
        if not isinstance(dual_side_position, bool):
            raise ExchangeTransportError(
                "The testnet returned an unreadable position-mode setting."
            )
        return "HEDGE" if dual_side_position else "ONE_WAY"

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
        return _parse_entries(payload, PositionInfo.from_api, "position data")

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
        try:
            return ExchangeOrder.from_api(data)
        except (ExchangeAPIError, TypeError, ValueError) as exc:
            raise OrderOutcomeUnknownError(
                "The order response could not be read; reconcile by client "
                "order id before any further submission.",
                client_order_id=request.client_order_id,
            ) from exc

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
                "POST",
                "/fapi/v1/algoOrder",
                request.to_algo_params(),
                signed=True,
            )
        except (ExchangeTimeoutError, ExchangeTransportError) as exc:
            raise OrderOutcomeUnknownError(
                "The protective order outcome is unknown; reconcile by "
                "client algo id before any further submission.",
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
        data.setdefault("clientAlgoId", request.client_order_id)
        data.setdefault("orderType", request.order_type)
        data.setdefault("triggerPrice", request.stop_price)
        data.setdefault("closePosition", True)
        try:
            return ExchangeOrder.from_algo_api(data)
        except (ExchangeAPIError, TypeError, ValueError) as exc:
            raise OrderOutcomeUnknownError(
                "The protective order response could not be read; reconcile "
                "by client order id before any further submission.",
                client_order_id=request.client_order_id,
            ) from exc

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
        return _parse_record(payload, ExchangeOrder.from_api, "order payload")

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
        return _parse_record(payload, ExchangeOrder.from_api, "order payload")

    def get_all_orders(
        self, symbol: str, *, limit: int = 500
    ) -> list[ExchangeOrder]:
        """Return order history (signed, ``GET /fapi/v1/allOrders``).

        Unlike ``GET /fapi/v1/order``, this endpoint lists every order for
        the symbol, including cancelled, expired and rejected ones. It is
        the only witness that can positively show a non-resting order's
        terminal state, so an absent single-order lookup is never treated as
        proof that an order never existed.

        Args:
            symbol: Exchange symbol.
            limit: Maximum number of orders to return.

        Returns:
            The historical orders for the symbol.
        """
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if limit:
            params["limit"] = int(limit)
        payload = self._request("GET", "/fapi/v1/allOrders", params, signed=True)
        return _parse_entries(
            payload, ExchangeOrder.from_api, "order history"
        )

    def cancel_all_open_orders(self, symbol: str) -> None:
        """Cancel every open order for a symbol.

        Signed ``DELETE /fapi/v1/allOpenOrders``. Only safe when no tracked
        position is open on the symbol: a ``closePosition`` protective order
        must not be removed while the exposure it protects still exists.

        Args:
            symbol: Exchange symbol.
        """
        self._request(
            "DELETE",
            "/fapi/v1/allOpenOrders",
            {"symbol": _clean_symbol(symbol)},
            signed=True,
        )

    def get_open_orders(self, symbol: str | None = None) -> list[ExchangeOrder]:
        """Return current open orders (signed, ``GET /fapi/v1/openOrders``).

        This endpoint lists regular orders only. Conditional orders live on
        the Algo Service and are returned by
        :meth:`get_open_protective_orders`.
        """
        params: dict[str, object] = {}
        if symbol:
            params["symbol"] = _clean_symbol(symbol)
        payload = self._request("GET", "/fapi/v1/openOrders", params, signed=True)
        return _parse_entries(payload, ExchangeOrder.from_api, "open orders")

    # ------------------------------------------------------------------
    # Algo (conditional) orders
    # ------------------------------------------------------------------

    def get_protective_order(
        self,
        *,
        algo_id: int | None = None,
        client_algo_id: str | None = None,
    ) -> ExchangeOrder:
        """Query one conditional order (signed ``GET /fapi/v1/algoOrder``).

        Args:
            algo_id: Exchange algo id.
            client_algo_id: The persisted ``clientAlgoId`` to look up instead.

        Returns:
            The algo order as Binance reports it.

        Raises:
            ValueError: When neither or both identifiers are supplied.
            OrderNotFoundError: When the exchange does not know the order.
                That answer is never proof that an order never existed; see
                the documentation's 3-day / 90-day retention limits.
        """
        if (algo_id is None) == (client_algo_id is None):
            raise ValueError("Supply exactly one of algo_id or client_algo_id.")
        params: dict[str, object] = {}
        if algo_id is not None:
            params["algoId"] = int(algo_id)
        else:
            params["clientAlgoId"] = client_algo_id
        payload = self._request("GET", "/fapi/v1/algoOrder", params, signed=True)
        return _parse_record(
            payload, ExchangeOrder.from_algo_api, "algo order payload"
        )

    def get_open_protective_orders(
        self, symbol: str | None = None
    ) -> list[ExchangeOrder]:
        """Return open conditional orders (``GET /fapi/v1/openAlgoOrders``).

        Args:
            symbol: Optional exchange symbol filter.
        """
        params: dict[str, object] = {"algoType": "CONDITIONAL"}
        if symbol:
            params["symbol"] = _clean_symbol(symbol)
        payload = self._request(
            "GET", "/fapi/v1/openAlgoOrders", params, signed=True
        )
        return _parse_entries(
            payload, ExchangeOrder.from_algo_api, "open algo orders"
        )

    def get_all_protective_orders(
        self, symbol: str, *, limit: int = 500
    ) -> list[ExchangeOrder]:
        """Return conditional-order history (``GET /fapi/v1/allAlgoOrders``).

        The Algo Service order history is the only witness that can show a
        conditional order's terminal state. Like the regular order history it
        omits CANCELED/EXPIRED orders with no fill older than 3 days and any
        order older than 90 days, so an absence is never proof of death.

        Args:
            symbol: Exchange symbol (required by the endpoint).
            limit: Maximum number of orders to return.

        Returns:
            The historical algo orders for the symbol.
        """
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if limit:
            params["limit"] = int(limit)
        payload = self._request(
            "GET", "/fapi/v1/allAlgoOrders", params, signed=True
        )
        return _parse_entries(
            payload, ExchangeOrder.from_algo_api, "algo order history"
        )

    def cancel_protective_order(
        self,
        symbol: str,
        *,
        algo_id: int | None = None,
        client_algo_id: str | None = None,
    ) -> ExchangeOrder:
        """Cancel one conditional order (``DELETE /fapi/v1/algoOrder``).

        The endpoint identifies the order by ``algoId`` or ``clientAlgoId``
        only. ``symbol`` is used solely to build the returned record and is
        not sent.

        Args:
            symbol: Exchange symbol the order belongs to.
            algo_id: Exchange algo id.
            client_algo_id: The persisted ``clientAlgoId`` instead.

        Returns:
            A ``CANCELED`` order record. The exchange only answers success
            after the cancellation was accepted, so this is positive
            evidence and never a guessed outcome.

        Raises:
            ValueError: When neither or both identifiers are supplied.
            OrderNotFoundError: When the order does not exist.
            ExchangeTransportError: When the success payload is unreadable.
        """
        if (algo_id is None) == (client_algo_id is None):
            raise ValueError("Supply exactly one of algo_id or client_algo_id.")
        if algo_id is not None and (
            isinstance(algo_id, bool) or int(algo_id) <= 0
        ):
            raise ValueError("algo_id must be a positive integer.")
        if client_algo_id is not None and (
            not isinstance(client_algo_id, str) or not client_algo_id.strip()
        ):
            raise ValueError("client_algo_id must be a non-empty string.")
        params: dict[str, object] = {}
        if algo_id is not None:
            params["algoId"] = int(algo_id)
        else:
            params["clientAlgoId"] = client_algo_id
        payload = self._request(
            "DELETE", "/fapi/v1/algoOrder", params, signed=True
        )
        if not isinstance(payload, Mapping) or not payload:
            raise ExchangeTransportError(
                "The testnet returned no algo cancellation payload."
            )
        code = payload.get("code")
        code_text = str(code).strip() if code is not None else None
        if code is not None and code_text not in {"0", "200"}:
            raise ExchangeAPIError(
                "The testnet did not confirm the algo cancellation "
                f"(code {code!r})."
            )
        raw_order_id = payload.get("algoId")
        confirmed_id = _positive_id(raw_order_id)
        if raw_order_id is not None and confirmed_id is None:
            raise ExchangeTransportError(
                "The testnet returned an unreadable algo cancellation id."
            )
        raw_client_id = payload.get("clientAlgoId")
        confirmed_client_id: str | None = None
        if raw_client_id is not None:
            if not isinstance(raw_client_id, str):
                raise ExchangeTransportError(
                    "The testnet returned an unreadable algo client id."
                )
            if raw_client_id.strip():
                confirmed_client_id = raw_client_id
        if algo_id is not None:
            if confirmed_id != int(algo_id):
                raise ExchangeTransportError(
                    "The testnet did not positively confirm the algo cancellation."
                )
        elif confirmed_client_id != client_algo_id:
            raise ExchangeTransportError(
                "The testnet did not positively confirm the algo cancellation."
            )
        return ExchangeOrder(
            order_id=confirmed_id or 0,
            client_order_id=confirmed_client_id or client_algo_id or "",
            symbol=_clean_symbol(symbol),
            side="",
            position_side="BOTH",
            status="CANCELED",
            orig_qty=Decimal(0),
            executed_qty=Decimal(0),
            avg_price=Decimal(0),
        )

    def cancel_all_protective_orders(self, symbol: str) -> None:
        """Cancel every open conditional order for a symbol.

        Signed ``DELETE /fapi/v1/algoOpenOrders``. Regular open orders are
        untouched; use :meth:`cancel_all_open_orders` for those.
        """
        self._request(
            "DELETE",
            "/fapi/v1/algoOpenOrders",
            {"symbol": _clean_symbol(symbol)},
            signed=True,
        )

    def get_fills(
        self, symbol: str, *, order_id: int | None = None
    ) -> list[OrderFill]:
        """Return execution fills (signed, ``GET /fapi/v1/userTrades``)."""
        params: dict[str, object] = {"symbol": _clean_symbol(symbol)}
        if order_id is not None:
            params["orderId"] = int(order_id)
        payload = self._request("GET", "/fapi/v1/userTrades", params, signed=True)
        return _parse_entries(payload, OrderFill.from_api, "fills")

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
