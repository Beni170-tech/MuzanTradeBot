"""Focused tests for the Binance Algo Service conditional-order migration.

``STOP_MARKET`` and ``TAKE_PROFIT_MARKET`` moved to the Algo Service on
2025-12-09, so they must be placed, queried and cancelled through
``/fapi/v1/algoOrder*.`` These tests pin that contract and the recovery
behaviour around it. Every exchange call goes through a fake transport, so no
credentials, network access or real order are involved.
"""

from __future__ import annotations

import pytest

from tests.test_exchange_execution_safety import (
    CREDS,
    Harness,
    RecordsTransport,
    _historical_order,
    _live_btc_position,
    _lose_stop_accept,
    _trade,
)
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeAPIError,
    ExchangeTransportError,
    ExchangeTimeoutError,
    OrderNotFoundError,
    OrderOutcomeUnknownError,
)
from trader.exchange.models import ExchangeOrder, ProtectiveOrderRequest
from trader.exchange.protection import ProtectionStatus
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrderStatus


def _client(transport: RecordsTransport) -> BinanceFuturesTestnetClient:
    return BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )


def _request(
    *,
    order_type: str = "STOP_MARKET",
    client_order_id: str = "MTB-SL-ABC123456789",
    position_side: str | None = None,
) -> ProtectiveOrderRequest:
    return ProtectiveOrderRequest(
        symbol="BTCUSDT",
        order_type=order_type,
        side="SELL",
        stop_price="98",
        client_order_id=client_order_id,
        position_side=position_side,
    )


def _algo_posts(transport: RecordsTransport) -> list:
    return [
        call
        for call in transport.calls
        if call.method == "POST" and call.url.endswith("/fapi/v1/algoOrder")
    ]


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def test_algo_placement_uses_the_documented_endpoint_and_parameters():
    transport = RecordsTransport()
    client = _client(transport)

    order = client.submit_protective_order(_request())

    posts = _algo_posts(transport)
    assert len(posts) == 1
    params = posts[0].params
    assert params["algoType"] == "CONDITIONAL"
    assert params["symbol"] == "BTCUSDT"
    assert params["side"] == "SELL"
    assert params["type"] == "STOP_MARKET"
    assert params["triggerPrice"] == "98"
    assert params["closePosition"] == "true"
    assert params["clientAlgoId"] == "MTB-SL-ABC123456789"
    assert params["newOrderRespType"] == "RESULT"
    # Legacy conditional parameters would be rejected by the Algo Service.
    assert "stopPrice" not in params
    assert "newClientOrderId" not in params
    assert "quantity" not in params
    assert "reduceOnly" not in params

    assert order.order_id == 1001
    assert order.client_order_id == "MTB-SL-ABC123456789"
    assert order.order_type == "STOP_MARKET"
    assert order.stop_price == pytest.approx(98.0)
    assert order.status == "NEW"
    assert order.is_open()


def test_hedge_mode_algo_order_sends_position_side():
    transport = RecordsTransport()
    client = _client(transport)

    client.submit_protective_order(_request(position_side="SHORT"))

    params = _algo_posts(transport)[0].params
    assert params["positionSide"] == "SHORT"


def test_algo_timeout_is_an_unknown_outcome_and_is_not_retried():
    transport = RecordsTransport()
    transport.protective_error = ExchangeTimeoutError("timeout")
    client = _client(transport)

    with pytest.raises(OrderOutcomeUnknownError) as excinfo:
        client.submit_protective_order(_request())

    assert excinfo.value.client_order_id == "MTB-SL-ABC123456789"
    assert len(_algo_posts(transport)) == 1


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def test_algo_order_lookup_uses_client_algo_id_and_algo_id():
    transport = RecordsTransport()
    payload = {
        "algoId": 4242,
        "clientAlgoId": "MTB-SL-LOOKUP",
        "algoType": "CONDITIONAL",
        "orderType": "STOP_MARKET",
        "symbol": "BTCUSDT",
        "side": "SELL",
        "positionSide": "BOTH",
        "quantity": "0",
        "algoStatus": "NEW",
        "triggerPrice": "98",
        "closePosition": True,
    }
    transport.algo_order_lookup = {
        "MTB-SL-LOOKUP": payload,
        "4242": payload,
    }
    client = _client(transport)

    by_client = client.get_protective_order(client_algo_id="MTB-SL-LOOKUP")
    by_id = client.get_protective_order(algo_id=4242)

    assert by_client.order_id == by_id.order_id == 4242
    lookups = [
        call
        for call in transport.calls
        if call.method == "GET" and call.url.endswith("/fapi/v1/algoOrder")
    ]
    assert lookups[0].params["clientAlgoId"] == "MTB-SL-LOOKUP"
    assert lookups[1].params["algoId"] == 4242
    for call in lookups:
        assert "symbol" not in call.params


def test_algo_order_lookup_missing_raises_order_not_found():
    transport = RecordsTransport()
    client = _client(transport)

    with pytest.raises(OrderNotFoundError):
        client.get_protective_order(client_algo_id="MTB-SL-MISSING")


def test_open_and_historical_algo_listings_use_their_own_endpoints():
    transport = RecordsTransport()
    transport.open_algo_orders = [
        {
            "algoId": 11,
            "clientAlgoId": "MTB-SL-11",
            "orderType": "STOP_MARKET",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "algoStatus": "NEW",
            "triggerPrice": "98",
        }
    ]
    transport.all_algo_orders = [
        {
            "algoId": 12,
            "clientAlgoId": "MTB-TP-12",
            "orderType": "TAKE_PROFIT_MARKET",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "algoStatus": "CANCELED",
            "triggerPrice": "104",
        }
    ]
    client = _client(transport)

    open_orders = client.get_open_protective_orders("BTCUSDT")
    history = client.get_all_protective_orders("BTCUSDT")

    assert open_orders[0].status == "NEW"
    assert history[0].status == "CANCELED"
    calls = {call.url.rsplit("/", 1)[-1]: call for call in transport.calls}
    assert "symbol" in calls["openAlgoOrders"].params
    assert calls["allAlgoOrders"].params["symbol"] == "BTCUSDT"
    assert calls["allAlgoOrders"].params["limit"] == 500


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_algo_cancellation_uses_the_algo_endpoint_and_positive_evidence():
    transport = RecordsTransport()
    client = _client(transport)

    cancelled = client.cancel_protective_order(
        "BTCUSDT", client_algo_id="MTB-SL-CANCEL"
    )

    call = transport.calls[0]
    assert call.method == "DELETE"
    assert call.url.endswith("/fapi/v1/algoOrder")
    assert call.params["clientAlgoId"] == "MTB-SL-CANCEL"
    assert "symbol" not in call.params
    assert "origClientOrderId" not in call.params
    assert cancelled.status == "CANCELED"


def test_cancel_all_algo_orders_uses_the_algo_endpoint():
    transport = RecordsTransport()

    _client(transport).cancel_all_protective_orders("BTCUSDT")

    call = transport.calls[0]
    assert call.method == "DELETE"
    assert call.url.endswith("/fapi/v1/algoOpenOrders")
    assert call.params["symbol"] == "BTCUSDT"


def test_algo_cancellation_without_success_code_is_an_error():
    class _RefusingTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                from tests.test_exchange_execution_safety import _response

                return _response({"code": 500, "msg": "refused"})
            return super().request(method, url, params, headers, timeout)

    transport = _RefusingTransport()
    with pytest.raises(ExchangeAPIError):
        _client(transport).cancel_protective_order(
            "BTCUSDT", algo_id=1
        )


def test_algo_cancellation_rejects_an_empty_success_body():
    class _EmptyBodyTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                return HttpResponse(status=200, body="")
            return super().request(method, url, params, headers, timeout)

    with pytest.raises(ExchangeTransportError, match="no algo cancellation payload"):
        _client(_EmptyBodyTransport()).cancel_protective_order(
            "BTCUSDT", client_algo_id="MTB-SL-CANCEL"
        )


def test_algo_cancellation_requires_positive_confirmation():
    class _UnconfirmedTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                from tests.test_exchange_execution_safety import _response

                return _response({"msg": "success"})
            return super().request(method, url, params, headers, timeout)

    with pytest.raises(ExchangeTransportError, match="positively confirm"):
        _client(_UnconfirmedTransport()).cancel_protective_order(
            "BTCUSDT", client_algo_id="MTB-SL-CANCEL"
        )


def test_algo_cancellation_success_code_without_identity_is_rejected():
    class _CodeOnlyTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                from tests.test_exchange_execution_safety import _response

                return _response({"code": "200", "msg": "success"})
            return super().request(method, url, params, headers, timeout)

    with pytest.raises(ExchangeTransportError, match="positively confirm"):
        _client(_CodeOnlyTransport()).cancel_protective_order(
            "BTCUSDT", client_algo_id="MTB-SL-CANCEL"
        )


def test_algo_cancellation_rejects_a_mismatched_exchange_id():
    class _MismatchedTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                from tests.test_exchange_execution_safety import _response

                return _response({"code": "200", "algoId": 999, "msg": "success"})
            return super().request(method, url, params, headers, timeout)

    with pytest.raises(ExchangeTransportError, match="positively confirm"):
        _client(_MismatchedTransport()).cancel_protective_order(
            "BTCUSDT", algo_id=1
        )


def test_algo_cancellation_rejects_an_unreadable_id():
    class _UnreadableTransport(RecordsTransport):
        def request(self, method, url, params, headers, timeout):
            if method == "DELETE" and url.endswith("/fapi/v1/algoOrder"):
                from tests.test_exchange_execution_safety import _response

                return _response({"code": "200", "algoId": {"bad": 1}})
            return super().request(method, url, params, headers, timeout)

    with pytest.raises(ExchangeTransportError, match="unreadable algo cancellation"):
        _client(_UnreadableTransport()).cancel_protective_order(
            "BTCUSDT", algo_id=1
        )


# ---------------------------------------------------------------------------
# Backend placement and duplicate handling
# ---------------------------------------------------------------------------


def test_backend_places_both_legs_through_the_algo_service(tmp_path):
    harness = Harness(tmp_path)

    order = harness.backend.place_order(_trade())

    assert order is not None
    assert [
        entry["params"]["type"] for entry in harness.transport.protective_orders
    ] == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert record.stop_order_id is not None
    assert record.take_profit_order_id is not None
    # A successful placement never flattens the position.
    assert len(harness.transport.market_orders) == 1


def test_duplicate_client_algo_id_is_resolved_through_algo_lookup(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.duplicate_protective_once = True

    order = harness.backend.place_order(_trade())

    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert record.stop_order_id is not None
    lookups = [
        call
        for call in harness.transport.calls
        if call.method == "GET" and call.url.endswith("/fapi/v1/algoOrder")
    ]
    assert lookups, "a duplicate id must be reconciled, never trusted blindly"
    assert "clientAlgoId" in lookups[0].params
    # The duplicate is not a rejection: no flatten, no block.
    assert len(harness.transport.market_orders) == 1
    assert harness.backend.entries_blocked_reason is None


# ---------------------------------------------------------------------------
# Restart recovery
# ---------------------------------------------------------------------------


def test_restart_adopts_a_resting_algo_leg_after_a_lost_accept(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders = [
        {
            "algoId": 5002,
            "clientAlgoId": client_order_id,
            "algoType": "CONDITIONAL",
            "orderType": "STOP_MARKET",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "algoStatus": "NEW",
            "triggerPrice": "98",
            "closePosition": True,
        },
        {
            "algoId": record.take_profit_order_id,
            "clientAlgoId": record.take_profit_client_order_id,
            "algoType": "CONDITIONAL",
            "orderType": "TAKE_PROFIT_MARKET",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "algoStatus": "NEW",
            "triggerPrice": "104",
            "closePosition": True,
        },
    ]

    restarted = harness.new_backend()
    report = restarted.startup_reconcile()

    assert report.unprotected == ()
    restored_record = restarted.protection_for(order.order_id)
    assert restored_record is not None
    assert restored_record.stop_order_id == 5002
    assert restored_record.status is ProtectionStatus.PROTECTED
    assert restarted._submissions[client_order_id] == "accepted"
    assert restarted.symbol_entry_blocks == {}
    assert len(harness.transport.market_orders) == 1


def test_restart_keeps_an_unverifiable_algo_leg_blocked_without_flatten(
    tmp_path,
):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    harness.transport.all_algo_orders = []

    restarted = harness.new_backend()
    restarted.startup_reconcile()

    assert restarted._submissions[client_order_id] == "unknown"
    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert restarted.entries_blocked_reason == "protective_order_unresolved"
    # A missing lookup is not a rejection and never flattens anything.
    assert len(harness.transport.market_orders) == 1


def test_restart_neutralises_only_with_algo_history_evidence(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    harness.transport.all_algo_orders = [
        _historical_order(client_order_id, "EXPIRED")
    ]

    restarted = harness.new_backend()
    restarted.startup_reconcile()

    assert restarted._submissions[client_order_id] == "neutralised"
    assert restarted.symbol_entry_blocks == {}
    assert restarted.entries_blocked_reason is None
    assert harness.transport.cancel_all_algo_calls


def test_failed_algo_cancellation_never_clears_the_block(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.all_algo_orders = [
        _historical_order(client_order_id, "EXPIRED")
    ]
    harness.transport.cancel_error = ExchangeAPIError("cancel refused")

    harness.backend.reconcile_positions()

    # A failed cancellation is not success, even with terminal history.
    assert harness.backend._submissions[client_order_id] == "unknown"
    assert harness.backend.entries_blocked_reason == (
        "protective_order_unresolved"
    )
    assert len(harness.transport.market_orders) == 1


def test_algo_open_orders_outage_does_not_flatten_a_live_position(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders_error = ExchangeTransportError(
        "openAlgoOrders unavailable"
    )

    report = harness.backend.reconcile_positions()

    assert order.order_id in report.unprotected
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"
    # Verification failed; the exposure was not flattened on that basis.
    assert len(harness.transport.market_orders) == 1


# ---------------------------------------------------------------------------
# Status mapping and close cancellation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["TRIGGERED", "FINISHED", "CANCELED"])
def test_algo_terminal_statuses_are_not_open(status):
    order = ExchangeOrder.from_algo_api(
        {
            "algoId": 1,
            "clientAlgoId": "MTB-SL-STATUS",
            "orderType": "STOP_MARKET",
            "symbol": "BTCUSDT",
            "side": "SELL",
            "algoStatus": status,
            "triggerPrice": "98",
        }
    )

    assert order.is_terminal()
    assert not order.is_open()


def test_confirmed_close_cancels_both_legs_through_the_algo_endpoint(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    closed = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.TAKEN_PROFIT
    )

    assert closed.status is PaperOrderStatus.TAKEN_PROFIT
    assert len(harness.transport.cancels) == 2
    for call in harness.transport.cancels:
        assert "algoId" in call or "clientAlgoId" in call
        assert "orderId" not in call
        assert "origClientOrderId" not in call
    assert harness.transport.cancel_all_algo_calls == []
