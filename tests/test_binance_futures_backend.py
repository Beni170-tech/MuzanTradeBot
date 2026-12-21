"""Tests for the Binance Futures testnet execution backend.

All exchange traffic goes through a fake transport, so these tests need no
credentials, no network access and place no real order.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest

from trader.exchange.auth import BinanceCredentials
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeAPIError,
    ExchangeTimeoutError,
    OrderOutcomeUnknownError,
)
from trader.exchange.transport import HttpResponse
from trader.paper.order import PaperOrderSide, PaperOrderStatus
from trader.trade import Trade

CREDS = BinanceCredentials(api_key="api-key-value", api_secret="api-secret-value")


def _response(payload, status: int = 200) -> HttpResponse:
    import json

    return HttpResponse(status=status, body=json.dumps(payload))


class FakeTransport:
    """Scripted transport for order traffic.

    Exchange-info, position-mode, MARKET order and lookup requests consume
    the scripted ``responses`` queue. Protective orders (``STOP_MARKET`` /
    ``TAKE_PROFIT_MARKET``), open-order listings and cancellations are
    answered automatically, so a test only scripts the traffic it is
    actually asserting on.

    Position listings (``GET /fapi/v3/positionRisk``) are answered from
    :attr:`positions`, or one at a time from :attr:`position_responses` when
    a test needs the exposure to change between reads (for example a close
    that is verified before and after submission). The default is flat.
    """

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[SimpleNamespace] = []
        self.protective_orders: list[dict] = []
        self.positions: list[dict] = []
        self.position_responses: list[list[dict]] = []
        self._next_order_id = 30_000_000

    def _protective_order(self, params) -> dict:
        self._next_order_id += 1
        return {
            "algoId": self._next_order_id,
            "clientAlgoId": params.get("clientAlgoId", ""),
            "algoType": "CONDITIONAL",
            "orderType": params["type"],
            "symbol": params["symbol"],
            "side": params["side"],
            "positionSide": params.get("positionSide", "BOTH"),
            "quantity": "0",
            "algoStatus": "NEW",
            "triggerPrice": params.get("triggerPrice", "0"),
            "closePosition": True,
            "createTime": 1_700_000_000_000,
            "updateTime": 1_700_000_000_000,
        }

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        self.calls.append(
            SimpleNamespace(
                method=method, url=url, params=dict(params), headers=dict(headers)
            )
        )
        path = url.split("testnet.binancefuture.com", 1)[-1]

        if method == "POST" and path == "/fapi/v1/algoOrder":
            if params.get("type") not in {"STOP_MARKET", "TAKE_PROFIT_MARKET"}:
                raise AssertionError("unexpected algo order type")
            payload = self._protective_order(params)
            self.protective_orders.append(payload)
            return _response(payload)
        if path == "/fapi/v3/positionRisk":
            if self.position_responses:
                return _response(self.position_responses.pop(0))
            return _response(self.positions)
        if path == "/fapi/v1/openOrders":
            return _response([])
        if path == "/fapi/v1/openAlgoOrders":
            return _response(list(self.protective_orders))
        if path == "/fapi/v1/algoOpenOrders" and method == "DELETE":
            self.protective_orders = []
            return _response({"code": 200, "msg": "done"})
        if method == "DELETE" and path == "/fapi/v1/algoOrder":
            algo_id = params.get("algoId")
            client_algo_id = params.get("clientAlgoId")
            self.protective_orders = [
                order
                for order in self.protective_orders
                if str(order["algoId"]) != str(algo_id)
                and order["clientAlgoId"] != client_algo_id
            ]
            return _response(
                {
                    "algoId": algo_id or 900_000,
                    "clientAlgoId": client_algo_id or "",
                    "code": "200",
                    "msg": "success",
                }
            )

        if not self.responses:
            raise AssertionError("Unexpected exchange request.")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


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
                ],
            }
        ]
    }


def _position_mode(hedge: bool = False) -> dict:
    return {"dualSidePosition": hedge}


def _filled_order(
    *,
    order_id: int = 22542179,
    side: str = "BUY",
    position_side: str = "BOTH",
    qty: str = "2",
    avg_price: str = "100.0",
) -> dict:
    return {
        "orderId": order_id,
        "symbol": "BTCUSDT",
        "side": side,
        "positionSide": position_side,
        "status": "FILLED",
        "origQty": qty,
        "executedQty": qty,
        "avgPrice": avg_price,
        "time": 1_700_000_000_000,
    }


def _trade(
    *,
    side: str = "LONG",
    symbol: str = "BTC",
    price: float = 100.0,
    position_size: float = 2.0009,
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
        trend="Bullish",
        signal="BUY" if side == "LONG" else "SELL",
        confidence=80,
        decision="BUY" if side == "LONG" else "SELL",
        risk_verdict=risk_verdict,
        position_size=position_size,
        stop_loss=stop_loss,
        take_profit=take_profit,
        side=side,
        approved=approved,
    )


def _backend(responses, *, guardian_mode: bool = True, quote_asset: str = "USDT"):
    transport = FakeTransport(responses)
    client = BinanceFuturesTestnetClient(
        CREDS, transport=transport, clock=lambda: 1_700_000_000.0
    )
    backend = BinanceFuturesTestnetBackend(
        client, quote_asset=quote_asset, guardian_mode=guardian_mode
    )
    return backend, transport


def _order_calls(transport: FakeTransport) -> list[SimpleNamespace]:
    return [
        call
        for call in transport.calls
        if call.method == "POST"
        and (
            call.url.endswith("/fapi/v1/order")
            or call.url.endswith("/fapi/v1/algoOrder")
        )
    ]


def _market_order_calls(transport: FakeTransport) -> list[SimpleNamespace]:
    """Return only MARKET order submissions (entries and closes)."""
    return [
        call for call in _order_calls(transport) if call.params.get("type") == "MARKET"
    ]


# ---------------------------------------------------------------------------
# Guardian Mode and paper default
# ---------------------------------------------------------------------------

def test_guardian_blocks_unapproved_trade_without_contacting_exchange() -> None:
    backend, transport = _backend([])
    result = backend.place_order(_trade(approved=False))
    assert result is None
    assert backend.last_rejection == "guardian_blocked"
    assert transport.calls == []


def test_guardian_blocks_non_approved_risk_verdict() -> None:
    backend, transport = _backend([])
    result = backend.place_order(_trade(risk_verdict="BLOCKED"))
    assert result is None
    assert backend.last_rejection == "guardian_blocked"
    assert transport.calls == []


def test_backend_built_without_guardian_mode_refuses_to_trade() -> None:
    backend, transport = _backend([], guardian_mode=False)
    result = backend.place_order(_trade())
    assert result is None
    assert backend.last_rejection == "guardian_mode_required"
    assert transport.calls == []


def test_guardian_cleared_long_trade_places_a_market_order() -> None:
    backend, transport = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    order = backend.place_order(_trade())
    assert order is not None
    assert order.side == PaperOrderSide.LONG
    assert order.paper is False
    assert order.status == PaperOrderStatus.OPEN
    assert order.entry_price == 100.0
    assert order.quantity == 2.0
    assert order.order_id == "BINANCE-22542179"

    sent = _market_order_calls(transport)
    assert len(sent) == 1
    assert sent[0].params["side"] == "BUY"
    assert sent[0].params["type"] == "MARKET"
    assert sent[0].params["quantity"] == "2"
    assert "positionSide" not in sent[0].params


def test_short_trade_is_sent_as_a_sell() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response(_filled_order(side="SELL")),
        ]
    )
    order = backend.place_order(
        _trade(side="SHORT", stop_loss=102.0, take_profit=96.0)
    )
    assert order is not None
    assert order.side == PaperOrderSide.SHORT
    assert _market_order_calls(transport)[0].params["side"] == "SELL"


def test_bare_symbol_is_mapped_to_the_configured_quote_asset() -> None:
    backend, _ = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    order = backend.place_order(_trade(symbol="BTC"))
    assert order is not None
    assert order.symbol == "BTCUSDT"


# ---------------------------------------------------------------------------
# Precision and rejection
# ---------------------------------------------------------------------------

def test_quantity_is_rounded_down_to_the_exchange_step_size() -> None:
    backend, transport = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    backend.place_order(_trade(position_size=2.0009))
    assert _market_order_calls(transport)[0].params["quantity"] == "2"


def test_untradeable_quantity_is_rejected_before_submission() -> None:
    backend, transport = _backend([_response(_exchange_info())])
    result = backend.place_order(_trade(position_size=0.0005))
    assert result is None
    assert backend.last_rejection == "quantity_not_tradeable"
    assert _order_calls(transport) == []


def test_rejected_order_returns_none_and_is_not_retried() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response({"code": -4164, "msg": "Notional too small."}, status=400),
        ]
    )
    result = backend.place_order(_trade())
    assert result is None
    assert backend.last_rejection == "order_rejected"
    assert len(_order_calls(transport)) == 1
    assert backend.get_open_positions() == ()


def test_exchange_failure_never_falls_back_to_paper() -> None:
    backend, transport = _backend(
        [_response({"code": -1000, "msg": "Internal error."}, status=500)]
    )
    with pytest.raises(ExchangeAPIError):
        backend.place_order(_trade())
    assert _order_calls(transport) == []
    assert backend.get_open_positions() == ()
    assert backend.last_rejection is None


# ---------------------------------------------------------------------------
# Duplicate protection and unknown outcomes
# ---------------------------------------------------------------------------

def test_duplicate_trade_is_not_submitted_twice() -> None:
    backend, transport = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    first = backend.place_order(_trade())
    second = backend.place_order(_trade())
    assert first is not None
    assert second is None
    assert backend.last_rejection == "duplicate_order"
    assert len(_market_order_calls(transport)) == 1
    assert len(backend.get_open_positions()) == 1


def test_unknown_outcome_reconciles_by_client_id_and_never_resubmits() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            ExchangeTimeoutError("network failure"),
            _response(_filled_order()),
            _response([]),
        ]
    )
    order = backend.place_order(_trade())
    assert order is not None
    assert order.order_id == "BINANCE-22542179"
    assert len(_market_order_calls(transport)) == 1
    # Reconciliation queried the order by client order id.
    lookups = [
        call
        for call in transport.calls
        if call.url.endswith("/fapi/v1/order") and call.method == "GET"
    ]
    assert len(lookups) == 1
    assert "origClientOrderId" in lookups[0].params


def test_unknown_outcome_raises_when_reconciliation_finds_nothing() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            ExchangeTimeoutError("network failure"),
            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
        ]
    )
    with pytest.raises(OrderOutcomeUnknownError):
        backend.place_order(_trade())
    assert len(_order_calls(transport)) == 1
    assert backend.get_open_positions() == ()


def test_unknown_submission_is_reconciled_before_a_second_attempt() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            ExchangeTimeoutError("network failure"),
            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
            _response({"code": -2013, "msg": "Order does not exist."}, status=400),
        ]
    )
    with pytest.raises(OrderOutcomeUnknownError):
        backend.place_order(_trade())

    result = backend.place_order(_trade())
    assert result is None
    assert backend.last_rejection == "duplicate_order_pending_reconciliation"
    assert len(_market_order_calls(transport)) == 1
    assert backend.get_open_positions() == ()


# ---------------------------------------------------------------------------
# Position mode and closure
# ---------------------------------------------------------------------------

def test_one_way_close_is_reduce_only_sell() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode(hedge=False)),
            _response(_filled_order()),
            _response(_filled_order(side="SELL", qty="2", avg_price="110.0")),
        ]
    )
    order = backend.place_order(_trade())
    assert order is not None

    closed = backend.close_order(
        order, 110.0, PaperOrderStatus.TAKEN_PROFIT
    )
    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
    assert closed.exit_price == 110.0
    assert closed.realized_pnl == pytest.approx(20.0)
    assert backend.get_closed_count() == 1
    assert backend.get_open_positions() == ()

    close_params = _market_order_calls(transport)[1].params
    assert close_params["side"] == "SELL"
    assert close_params["reduceOnly"] == "true"
    assert "positionSide" not in close_params


def test_hedge_mode_uses_position_side_and_never_reduce_only() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode(hedge=True)),
            _response(_filled_order(side="BUY", position_side="LONG")),
            _response(
                _filled_order(
                    order_id=22542180, side="SELL", position_side="LONG",
                    avg_price="110.0",
                )
            ),
        ]
    )
    # Hedge closes verify the exchange exposure first and after the fill.
    transport.position_responses = [
        [
            {
                "symbol": "BTCUSDT",
                "positionSide": "LONG",
                "positionAmt": "2",
                "entryPrice": "100",
                "unRealizedProfit": "0",
            }
        ],
        [],
    ]
    order = backend.place_order(_trade())
    assert order is not None
    assert _market_order_calls(transport)[0].params["positionSide"] == "LONG"

    backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
    close_params = _market_order_calls(transport)[1].params
    assert close_params["side"] == "SELL"
    assert close_params["positionSide"] == "LONG"
    assert "reduceOnly" not in close_params


def test_closing_an_unknown_order_is_rejected_without_an_order() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response(_filled_order()),
            _response(_filled_order(side="SELL", avg_price="110.0")),
        ]
    )
    order = backend.place_order(_trade())
    assert order is not None
    backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
    before = len(_market_order_calls(transport))
    with pytest.raises(ValueError):
        backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
    assert len(_market_order_calls(transport)) == before


def test_unknown_close_is_reconciled_before_any_second_close() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response(_filled_order()),
            ExchangeTimeoutError("network failure"),
            _response(_filled_order(order_id=22542180, side="SELL", avg_price="110.0")),
            _response([]),
        ]
    )
    order = backend.place_order(_trade())
    assert order is not None

    with pytest.raises(OrderOutcomeUnknownError):
        backend.close_order(order, 110.0, PaperOrderStatus.TAKEN_PROFIT)
    # The position stays tracked and open locally: no close is invented.
    assert backend.get_open_positions() == (order,)
    assert backend.get_closed_count() == 0
    # Entry POST + the one unanswered close POST: no retry was attempted.
    assert len(_market_order_calls(transport)) == 2

    # A second close is not submitted; the earlier close is reconciled first.
    closed = backend.close_order(order, 105.0, PaperOrderStatus.TAKEN_PROFIT)
    assert closed.status == PaperOrderStatus.TAKEN_PROFIT
    assert closed.exit_price == 110.0  # exchange fill is authoritative
    assert backend.get_open_positions() == ()
    assert len(_market_order_calls(transport)) == 2


def test_exchange_side_stop_and_target_are_placed_and_verified() -> None:
    backend, transport = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    order = backend.place_order(_trade())
    assert order is not None
    assert backend.has_exchange_stop is True

    protective = [
        call for call in _order_calls(transport) if call.params.get("type") != "MARKET"
    ]
    assert [call.params["type"] for call in protective] == [
        "STOP_MARKET",
        "TAKE_PROFIT_MARKET",
    ]
    assert all(call.params["closePosition"] == "true" for call in protective)
    record = backend.protection_for(order)
    assert record is not None and record.status.value == "PROTECTED"


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def test_reconciliation_closes_missing_positions_and_reports_untracked() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response(_filled_order()),
        ]
    )
    transport.positions = [
        {
            "symbol": "ETHUSDT",
            "positionSide": "BOTH",
            "positionAmt": "1.5",
            "entryPrice": "2000",
            "unRealizedProfit": "0",
        }
    ]
    order = backend.place_order(_trade())
    assert order is not None

    report = backend.reconcile_positions()
    assert report.closed_locally == (order.order_id,)
    assert backend.get_open_positions() == ()
    assert backend.get_closed_count() == 1
    assert backend.get_closed_positions_by_symbol("BTC")[0].status == (
        PaperOrderStatus.CLOSED_BY_MARKET
    )
    assert [p.symbol for p in report.untracked_positions] == ["ETHUSDT"]


def test_reconciliation_matches_and_flags_quantity_mismatch() -> None:
    backend, transport = _backend(
        [
            _response(_exchange_info()),
            _response(_position_mode()),
            _response(_filled_order()),
        ]
    )
    transport.positions = [
        {
            "symbol": "BTCUSDT",
            "positionSide": "BOTH",
            "positionAmt": "1.0",
            "entryPrice": "100",
            "unRealizedProfit": "0",
        }
    ]
    order = backend.place_order(_trade())
    assert order is not None

    report = backend.reconcile_positions()
    assert report.matched == (order.order_id,)
    assert report.quantity_mismatches == (order.order_id,)
    assert report.closed_locally == ()
    assert backend.get_open_positions() == (order,)


def test_position_queries_and_pnl_use_tracked_records() -> None:
    backend, _ = _backend(
        [_response(_exchange_info()), _response(_position_mode()), _response(_filled_order())]
    )
    order = backend.place_order(_trade())
    assert order is not None
    order.mark_to_market(110.0)

    assert backend.get_open_positions_by_symbol("btc") == (order,)
    assert backend.get_open_pnl() == pytest.approx(20.0)
    assert backend.get_total_realized_pnl() == 0.0
    assert backend.get_total_realized_pnl_by_symbol("BTC") == 0.0
    assert Decimal(str(backend.get_closed_count())) == Decimal("0")
