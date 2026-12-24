"""Tests for the Binance USDⓈ-M Futures testnet REST client.

Every test uses a fake HTTP transport: no credentials, no network and no
real order are involved.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest

from trader.exchange.auth import BinanceCredentials, sign_params
from trader.exchange.binance_futures import (
    TESTNET_BASE_URL,
    BinanceFuturesTestnetClient,
)
from trader.exchange.errors import (
    ExchangeAPIError,
    ExchangeAuthError,
    ExchangeConfigurationError,
    ExchangeRateLimitError,
    ExchangeTimeoutError,
    ExchangeTransportError,
    LiveExecutionForbiddenError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
)
from trader.exchange.models import MarketOrderRequest
from trader.exchange.transport import HttpResponse

CREDS = BinanceCredentials(api_key="api-key-value", api_secret="api-secret-value")


def _response(payload, status: int = 200) -> HttpResponse:
    import json

    return HttpResponse(status=status, body=json.dumps(payload))


class FakeTransport:
    """Records requests and replays queued responses/exceptions."""

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[SimpleNamespace] = []

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        self.calls.append(
            SimpleNamespace(
                method=method,
                url=url,
                params=dict(params),
                headers=dict(headers),
                timeout=timeout,
            )
        )
        if not self.responses:
            raise AssertionError("Unexpected exchange request.")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(responses) -> tuple[BinanceFuturesTestnetClient, FakeTransport]:
    transport = FakeTransport(responses)
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    return client, transport


def _exchange_info(symbol: str = "BTCUSDT") -> dict:
    return {
        "symbols": [
            {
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
                    {
                        "filterType": "MARKET_LOT_SIZE",
                        "minQty": "0.002",
                        "maxQty": "500",
                        "stepSize": "0.002",
                    },
                    {"filterType": "MIN_NOTIONAL", "notional": "5"},
                ],
            }
        ]
    }


def _filled_order(**overrides) -> dict:
    payload = {
        "orderId": 22542179,
        "clientOrderId": "MTB-LONG-ABCDEF123456",
        "symbol": "BTCUSDT",
        "side": "BUY",
        "positionSide": "BOTH",
        "status": "FILLED",
        "origQty": "2",
        "executedQty": "2",
        "avgPrice": "100.0",
        "time": 1_700_000_000_000,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Connectivity and configuration
# ---------------------------------------------------------------------------

def test_successful_testnet_connection() -> None:
    client, transport = _client([_response({}), _response({"serverTime": 123})])
    assert client.ping() is True
    assert client.get_server_time() == 123
    assert transport.calls[0].url == "https://testnet.binancefuture.com/fapi/v1/ping"
    assert transport.calls[0].headers["X-MBX-APIKEY"] == "api-key-value"


def test_client_refuses_the_live_binance_endpoint() -> None:
    with pytest.raises(LiveExecutionForbiddenError):
        BinanceFuturesTestnetClient(CREDS, base_url="https://fapi.binance.com")
    with pytest.raises(LiveExecutionForbiddenError):
        BinanceFuturesTestnetClient(CREDS, base_url="http://testnet.binancefuture.com")
    with pytest.raises(LiveExecutionForbiddenError):
        BinanceFuturesTestnetClient(
            CREDS, base_url="https://testnet.binancefuture.com/../fapi"
        )
    with pytest.raises(LiveExecutionForbiddenError):
        BinanceFuturesTestnetClient(
            CREDS, base_url="https://testnet.binancefuture.com:8443"
        )
    with pytest.raises(ExchangeConfigurationError):
        BinanceFuturesTestnetClient(
            CREDS, base_url="https://testnet.binancefuture.com:notaport"
        )


def test_client_rejects_an_invalid_recv_window() -> None:
    with pytest.raises(ExchangeConfigurationError):
        BinanceFuturesTestnetClient(CREDS, recv_window_ms=0)


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def test_signed_request_has_fresh_timestamp_recv_window_and_signature() -> None:
    client, transport = _client(
        [_response([{"asset": "USDT", "balance": "10", "availableBalance": "9",
                     "crossUnPnl": "0"}])]
    )
    client.get_balances()
    sent = transport.calls[0].params
    assert sent["timestamp"] == 1_700_000_000_000
    assert sent["recvWindow"] == 5000
    unsigned = {key: value for key, value in sent.items() if key != "signature"}
    assert sent["signature"] == sign_params(CREDS.api_secret, unsigned)


def test_authentication_failure_raises_redacted_auth_error() -> None:
    client, _ = _client(
        [
            _response(
                {"code": -2015, "msg": "Invalid API-key, IP, or permissions."},
                status=401,
            )
        ]
    )
    with pytest.raises(ExchangeAuthError) as excinfo:
        client.get_account()
    assert excinfo.value.status == 401
    assert excinfo.value.code == -2015
    assert CREDS.api_key not in str(excinfo.value)
    assert CREDS.api_secret not in str(excinfo.value)


def test_invalid_credentials_fail_before_any_request() -> None:
    with pytest.raises(ExchangeConfigurationError):
        BinanceCredentials(api_key="", api_secret="secret")
    transport = FakeTransport([])
    client = BinanceFuturesTestnetClient(
        BinanceCredentials(api_key="k", api_secret="s"), transport=transport
    )
    assert transport.calls == []
    assert client.base_url == TESTNET_BASE_URL


def test_rate_limit_is_reported_as_rate_limit_error() -> None:
    client, _ = _client(
        [_response({"code": -1003, "msg": "Too many requests."}, status=429)]
    )
    with pytest.raises(ExchangeRateLimitError):
        client.get_account()


# ---------------------------------------------------------------------------
# Account, market data and filters
# ---------------------------------------------------------------------------

def test_balance_retrieval() -> None:
    client, transport = _client(
        [
            _response(
                [
                    {
                        "asset": "USDT",
                        "balance": "123.45",
                        "availableBalance": "120.00",
                        "crossUnPnl": "-1.5",
                    }
                ]
            )
        ]
    )
    balance = client.get_balance("USDT")
    assert balance.balance == Decimal("123.45")
    assert balance.available_balance == Decimal("120.00")
    assert balance.cross_unrealized_pnl == Decimal("-1.5")
    assert transport.calls[0].url.endswith("/fapi/v2/balance")


def test_mark_price_retrieval() -> None:
    client, transport = _client([_response({"symbol": "BTCUSDT", "markPrice": "100.5"})])
    assert client.get_mark_price("btcusdt") == Decimal("100.5")
    assert transport.calls[0].params == {"symbol": "BTCUSDT"}


def test_exchange_symbol_filters_are_parsed() -> None:
    client, _ = _client([_response(_exchange_info())])
    filters = client.get_symbol_filters("BTCUSDT")
    assert filters.tick_size == Decimal("0.1")
    assert filters.step_size == Decimal("0.001")
    assert filters.effective_step_size == Decimal("0.002")
    assert filters.effective_min_qty == Decimal("0.002")
    assert filters.min_notional == Decimal("5")


def test_unknown_symbol_is_reported() -> None:
    client, _ = _client([_response(_exchange_info())])
    with pytest.raises(ExchangeAPIError, match="not listed"):
        client.get_symbol_filters("DOGEUSDT")


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "side,position_side,exchange_side",
    [("LONG", "LONG", "BUY"), ("SHORT", "SHORT", "SELL")],
)
def test_long_and_short_market_order_construction(
    side: str, position_side: str, exchange_side: str
) -> None:
    client, transport = _client(
        [_response(_filled_order(side=exchange_side, positionSide=position_side))]
    )
    request = MarketOrderRequest(
        symbol="BTCUSDT",
        side=exchange_side,
        quantity="0.002",
        client_order_id="MTB-TEST-1",
        position_side=position_side,
    )
    order = client.submit_market_order(request)
    assert order.status == "FILLED"
    assert order.executed_qty == Decimal("2")
    assert order.avg_price == Decimal("100.0")

    sent = transport.calls[0]
    assert sent.method == "POST"
    assert sent.url.endswith("/fapi/v1/order")
    params = sent.params
    assert params["type"] == "MARKET"
    assert params["side"] == exchange_side
    assert params["positionSide"] == position_side
    assert params["quantity"] == "0.002"
    assert params["newClientOrderId"] == "MTB-TEST-1"
    assert params["newOrderRespType"] == "RESULT"
    assert "reduceOnly" not in params
    assert "signature" in params


def test_one_way_reduce_only_close_construction() -> None:
    client, transport = _client([_response(_filled_order(side="SELL"))])
    client.submit_market_order(
        MarketOrderRequest(
            symbol="BTCUSDT",
            side="SELL",
            quantity="2",
            client_order_id="MTB-CLOSE-1",
            reduce_only=True,
        )
    )
    params = transport.calls[0].params
    assert params["reduceOnly"] == "true"
    assert "positionSide" not in params


def test_rejected_order_is_reported_as_rejection() -> None:
    client, transport = _client(
        [
            _response(
                {"code": -4164, "msg": "Order's notional must be no smaller than 5."},
                status=400,
            )
        ]
    )
    with pytest.raises(OrderRejectedError) as excinfo:
        client.submit_market_order(
            MarketOrderRequest(
                symbol="BTCUSDT",
                side="BUY",
                quantity="0.001",
                client_order_id="MTB-REJECTED",
            )
        )
    assert excinfo.value.code == -4164
    assert len(transport.calls) == 1


def test_network_timeout_on_submission_is_an_unknown_outcome() -> None:
    client, transport = _client([ExchangeTimeoutError("network failure")])
    with pytest.raises(OrderOutcomeUnknownError) as excinfo:
        client.submit_market_order(
            MarketOrderRequest(
                symbol="BTCUSDT",
                side="BUY",
                quantity="0.002",
                client_order_id="MTB-UNKNOWN-1",
            )
        )
    assert excinfo.value.client_order_id == "MTB-UNKNOWN-1"
    assert len(transport.calls) == 1  # no automatic retry


def test_binance_unknown_status_code_is_an_unknown_outcome() -> None:
    client, transport = _client(
        [
            _response(
                {"code": -1007, "msg": "Timeout waiting for response."}, status=504
            )
        ]
    )
    with pytest.raises(OrderOutcomeUnknownError):
        client.submit_market_order(
            MarketOrderRequest(
                symbol="BTCUSDT",
                side="BUY",
                quantity="0.002",
                client_order_id="MTB-UNKNOWN-2",
            )
        )
    assert len(transport.calls) == 1


def test_order_status_and_fill_verification() -> None:
    client, transport = _client(
        [
            _response(_filled_order()),
            _response(
                [
                    {
                        "id": 1,
                        "orderId": 22542179,
                        "symbol": "BTCUSDT",
                        "side": "BUY",
                        "positionSide": "BOTH",
                        "price": "100.0",
                        "qty": "2",
                        "commission": "0.1",
                        "commissionAsset": "USDT",
                        "realizedPnl": "0",
                    }
                ]
            ),
        ]
    )
    order, fills = client.verify_fill("BTCUSDT", order_id=22542179)
    assert order.is_filled()
    assert fills[0].qty == Decimal("2")
    assert transport.calls[0].params["orderId"] == 22542179
    assert transport.calls[1].url.endswith("/fapi/v1/userTrades")


def test_position_mode_and_positions_are_read() -> None:
    client, transport = _client(
        [
            _response({"dualSidePosition": True}),
            _response(
                [
                    {
                        "symbol": "BTCUSDT",
                        "positionSide": "LONG",
                        "positionAmt": "0.5",
                        "entryPrice": "100.0",
                        "unRealizedProfit": "2.0",
                        "leverage": "3",
                    }
                ]
            ),
        ]
    )
    assert client.get_position_mode() == "HEDGE"
    positions = client.get_positions("BTCUSDT")
    assert positions[0].position_side == "LONG"
    assert positions[0].position_amt == Decimal("0.5")
    assert transport.calls[1].url.endswith("/fapi/v3/positionRisk")


def test_malformed_position_mode_is_rejected() -> None:
    client, _ = _client([_response({"dualSidePosition": "false"})])
    with pytest.raises(ExchangeTransportError, match="unreadable position-mode"):
        client.get_position_mode()


@pytest.mark.parametrize(
    "payload",
    [
        _filled_order(orderId={"bad": 1}),
        _filled_order(origQty="not-a-number"),
    ],
)
def test_malformed_successful_market_order_is_an_unknown_outcome(payload):
    client, transport = _client([_response(payload)])
    with pytest.raises(OrderOutcomeUnknownError) as excinfo:
        client.submit_market_order(
            MarketOrderRequest(
                symbol="BTCUSDT",
                side="BUY",
                quantity="0.002",
                client_order_id="MTB-MALFORMED-FILL",
            )
        )
    assert excinfo.value.client_order_id == "MTB-MALFORMED-FILL"
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"algoId": {"bad": 1}, "algoStatus": "NEW"},
        {"algoId": 10, "algoStatus": "NEW", "triggerPrice": "not-a-number"},
    ],
)
def test_malformed_successful_protective_order_is_an_unknown_outcome(payload):
    from trader.exchange.models import ProtectiveOrderRequest

    client, transport = _client([_response(payload)])
    with pytest.raises(OrderOutcomeUnknownError) as excinfo:
        client.submit_protective_order(
            ProtectiveOrderRequest(
                symbol="BTCUSDT",
                order_type="STOP_MARKET",
                side="SELL",
                stop_price="98",
                client_order_id="MTB-SL-MALFORMED",
            )
        )
    assert excinfo.value.client_order_id == "MTB-SL-MALFORMED"
    assert len(transport.calls) == 1


def test_malformed_order_lookup_is_a_transport_error() -> None:
    client, _ = _client([_response({"orderId": {"bad": 1}})])
    with pytest.raises(ExchangeTransportError, match="unreadable order payload"):
        client.get_order("BTCUSDT", order_id=1)


def test_malformed_algo_lookup_is_a_transport_error() -> None:
    client, _ = _client([_response({"algoId": "not-an-integer"})])
    with pytest.raises(ExchangeTransportError, match="unreadable algo order"):
        client.get_protective_order(algo_id=1)


@pytest.mark.parametrize(
    "operation",
    [
        lambda client: client.get_balances(),
        lambda client: client.get_positions(),
        lambda client: client.get_open_orders(),
        lambda client: client.get_all_orders("BTCUSDT"),
        lambda client: client.get_open_protective_orders(),
        lambda client: client.get_all_protective_orders("BTCUSDT"),
        lambda client: client.get_fills("BTCUSDT"),
    ],
)
def test_malformed_list_entries_are_rejected_not_skipped(operation) -> None:
    client, _ = _client([_response([None])])
    with pytest.raises(ExchangeTransportError, match="unreadable"):
        operation(client)
