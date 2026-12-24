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

import copy
import errno
import json
import os
import stat
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

import trader.exchange.state as exchange_state
import trader.paper.storage as paper_storage
from trader.exchange.auth import BinanceCredentials
from trader.exchange.backend import BinanceFuturesTestnetBackend
from trader.exchange.binance_futures import BinanceFuturesTestnetClient
from trader.exchange.errors import (
    ExchangeError,
    ExchangeStateError,
    ExchangeTimeoutError,
    ExchangeTransportError,
    OrderNotFoundError,
    OrderOutcomeUnknownError,
    OrderRejectedError,
)
from trader.exchange.protection import ProtectionStatus, protection_label
from trader.exchange.state import ExchangeStateSnapshot, ExchangeStateStore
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
        self.cancel_all_calls: list[dict] = []
        self.positions: list[dict] = []
        self.open_orders: list[dict] = []
        self.all_orders: list[dict] = []
        self.order_lookup: dict[str, dict] = {}
        # Conditional orders live on the Algo Service and use their own
        # listings, lookup table and cancellation endpoint.
        self.open_algo_orders: list[dict] = []
        self.all_algo_orders: list[dict] = []
        self.algo_order_lookup: dict[str, dict] = {}
        self.cancel_all_algo_calls: list[dict] = []
        self.next_order_id = 1000
        self.market_response = None
        self.protective_response = None
        self.market_error: Exception | None = None
        self.protective_error: Exception | None = None
        #: When set, the next protective POST answers -4116 and the order is
        #: kept resting under the same client order id.
        self.duplicate_protective_once = False
        #: Persistent failures (never cleared) used to prove that an
        #: unavailable exchange never clears a block.
        self.order_lookup_error: Exception | None = None
        self.open_orders_error: Exception | None = None
        self.all_orders_error: Exception | None = None
        self.algo_order_lookup_error: Exception | None = None
        self.open_algo_orders_error: Exception | None = None
        self.all_algo_orders_error: Exception | None = None
        self.cancel_error: Exception | None = None
        #: Per-order cancellation failures, keyed by algoId/clientAlgoId/
        #: orderId. Lets one protective leg fail while the other succeeds.
        self.cancel_errors: dict[str, Exception] = {}
        #: Raw Binance error payloads answered for one cancellation, keyed by
        #: algoId/clientAlgoId/orderId. Lets a test exercise a real error code
        #: such as -2011 ("unknown order sent") through the HTTP layer.
        self.cancel_payloads: dict[str, dict] = {}
        self.exchange_info_symbols: list[dict] | None = None

    # -- helpers -------------------------------------------------------

    def _cancel_error_for(self, params: dict) -> Exception | None:
        """Return the failure configured for this cancellation, if any."""
        key = str(
            params.get("algoId")
            or params.get("clientAlgoId")
            or params.get("orderId")
            or params.get("origClientOrderId")
            or ""
        )
        if key in self.cancel_errors:
            return self.cancel_errors[key]
        return self.cancel_error

    def _cancel_payload(self, params: dict) -> dict | None:
        """Return a raw error payload configured for this cancellation."""
        key = str(
            params.get("algoId")
            or params.get("clientAlgoId")
            or params.get("orderId")
            or params.get("origClientOrderId")
            or ""
        )
        return self.cancel_payloads.get(key)

    def _filled_cancel_target(self, params: dict) -> bool:
        """Return True when a cancellation targets an already-filled order.

        Binance answers -2011 ("Unknown order sent.") once an order is no
        longer open, so cancelling a filled entry order is never reported as
        a cancellation. Modelling that here stops tests from assuming the
        exchange confirms a cancellation it would in fact refuse.
        """
        client_id = params.get("origClientOrderId")
        order_id = params.get("orderId")
        key = client_id if client_id is not None else str(order_id)
        candidates = [self.order_lookup.get(str(key))]
        candidates.extend(
            entry["payload"] for entry in self.market_orders
        )
        for payload in candidates:
            if not isinstance(payload, dict):
                continue
            if client_id is not None:
                matches = payload.get("clientOrderId") == client_id
            else:
                matches = payload.get("orderId") == order_id
            if matches and payload.get("status") == "FILLED":
                return True
        return False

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
            if self.open_orders_error is not None:
                raise self.open_orders_error
            return _response(self.open_orders)
        if path == "/fapi/v1/allOrders":
            if self.all_orders_error is not None:
                raise self.all_orders_error
            return _response(self.all_orders)
        if path == "/fapi/v1/openAlgoOrders":
            if self.open_algo_orders_error is not None:
                raise self.open_algo_orders_error
            return _response(self.open_algo_orders)
        if path == "/fapi/v1/allAlgoOrders":
            if self.all_algo_orders_error is not None:
                raise self.all_algo_orders_error
            return _response(self.all_algo_orders)
        if path == "/fapi/v1/allOpenOrders" and method == "DELETE":
            self.cancel_all_calls.append(dict(params))
            self.open_orders = []
            return _response({"code": 200, "msg": "cancelled"})
        if path == "/fapi/v1/algoOpenOrders" and method == "DELETE":
            self.cancel_all_algo_calls.append(dict(params))
            self.open_algo_orders = []
            return _response({"code": 200, "msg": "cancelled"})
        if path == "/fapi/v1/order" and method == "POST":
            order_type = params.get("type")
            if order_type != "MARKET":
                raise AssertionError(
                    "conditional orders must use /fapi/v1/algoOrder"
                )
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
        if path == "/fapi/v1/algoOrder" and method == "POST":
            if params.get("algoType") != "CONDITIONAL":
                raise AssertionError("algoType=CONDITIONAL is required")
            if "stopPrice" in params or "newClientOrderId" in params:
                raise AssertionError("legacy conditional parameters must not be sent")
            if self.duplicate_protective_once:
                self.duplicate_protective_once = False
                payload = self._resting_order(params)
                self.algo_order_lookup[params["clientAlgoId"]] = payload
                return _response(
                    {"code": -4116, "msg": "Duplicate client order id."}, 400
                )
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
            if self.order_lookup_error is not None:
                raise self.order_lookup_error
            key = params.get("origClientOrderId") or str(params.get("orderId"))
            payload = self.order_lookup.get(key)
            if payload is None:
                return _response({"code": -2013, "msg": "Order does not exist."}, 400)
            return _response(payload)
        if path == "/fapi/v1/algoOrder" and method == "GET":
            if self.algo_order_lookup_error is not None:
                raise self.algo_order_lookup_error
            key = params.get("clientAlgoId") or str(params.get("algoId"))
            payload = self.algo_order_lookup.get(key)
            if payload is None:
                return _response({"code": -2013, "msg": "Order does not exist."}, 400)
            return _response(payload)
        if path == "/fapi/v1/order" and method == "DELETE":
            self.cancels.append(dict(params))
            payload = self._cancel_payload(params)
            if payload is not None:
                return _response(payload, 400)
            error = self._cancel_error_for(params)
            if error is not None:
                raise error
            if self._filled_cancel_target(params):
                # The exchange only cancels resting orders.
                return _response(
                    {"code": -2011, "msg": "Unknown order sent."}, 400
                )
            return _response(
                {
                    "orderId": params.get("orderId") or 900_000,
                    "symbol": params.get("symbol"),
                    "status": "CANCELED",
                    "origQty": "0",
                    "executedQty": "0",
                    "avgPrice": "0",
                }
            )
        if path == "/fapi/v1/algoOrder" and method == "DELETE":
            self.cancels.append(dict(params))
            payload = self._cancel_payload(params)
            if payload is not None:
                return _response(payload, 400)
            error = self._cancel_error_for(params)
            if error is not None:
                raise error
            return _response(
                {
                    "algoId": params.get("algoId") or 900_000,
                    "clientAlgoId": params.get("clientAlgoId") or "",
                    "code": "200",
                    "msg": "success",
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
            "algoId": self._next_id(),
            "clientAlgoId": params["clientAlgoId"],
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


class FlakyStore:
    """State store whose writes fail at chosen points; reads always work.

    Args:
        path: State file to delegate to.
        fail_saves: 1-based save numbers that raise ``ExchangeStateError``.
        always_from: When set, every save from that number on raises.
    """

    def __init__(self, path, *, fail_saves=(), always_from=None) -> None:
        self._store = ExchangeStateStore(path)
        self._fail_saves = set(fail_saves)
        self._always_from = always_from
        self.saves = 0

    def load(self):
        return self._store.load()

    def save(self, snapshot) -> None:
        self.saves += 1
        if self.saves in self._fail_saves or (
            self._always_from is not None and self.saves >= self._always_from
        ):
            raise ExchangeStateError("simulated disk failure")
        self._store.save(snapshot)


class Harness:
    """One backend wired to a fake transport and a temp state file."""

    def __init__(self, tmp_path, *, with_store: bool = True, store=None) -> None:
        self.tmp_path = tmp_path
        self.transport = RecordsTransport()
        self.state_path = tmp_path / "exchange_state.json"
        if store is not None:
            self.store = store
        else:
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
    assert stop["params"]["algoType"] == "CONDITIONAL"
    assert stop["params"]["triggerPrice"] == "98"
    assert target["params"]["triggerPrice"] == "104"
    assert stop["params"]["closePosition"] == "true"
    assert target["params"]["closePosition"] == "true"
    assert stop["params"]["side"] == "SELL"
    assert stop["params"]["clientAlgoId"].startswith("MTB-SL-")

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


def test_missing_state_file_loads_as_an_empty_first_run(tmp_path):
    store = ExchangeStateStore(tmp_path / "exchange_state.json")

    assert store.load() == ExchangeStateSnapshot()


@pytest.mark.parametrize("raw", ["", "  \n\t"])
def test_empty_state_file_is_rejected(tmp_path, raw):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(raw, encoding="utf-8")

    with pytest.raises(ExchangeStateError, match="is empty"):
        ExchangeStateStore(state_path).load()


def test_state_file_without_version_is_rejected(tmp_path):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"submissions": {"client-1": "SUBMITTED"}}), encoding="utf-8"
    )

    with pytest.raises(ExchangeStateError, match="has no version"):
        ExchangeStateStore(state_path).load()


@pytest.mark.parametrize("version", [True, 1.0])
def test_state_file_with_non_integer_version_is_rejected(tmp_path, version):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"version": version}), encoding="utf-8"
    )

    with pytest.raises(ExchangeStateError, match="unsupported version"):
        ExchangeStateStore(state_path).load()


@pytest.mark.parametrize(
    "field", ["entries_blocked_reason", "entries_locked_reason"]
)
@pytest.mark.parametrize("value", [123, True, "", "   ", [], {}])
def test_malformed_state_safety_reason_is_rejected(tmp_path, field, value):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"version": 1, field: value}), encoding="utf-8"
    )

    with pytest.raises(ExchangeStateError, match="invalid"):
        ExchangeStateStore(state_path).load()


@pytest.mark.parametrize(
    "payload",
    [
        {"symbol_blocks": {"BTCUSDT": ""}},
        {"submissions": {"": "SUBMITTED"}},
        {"pending_close": {"1001": "  "}},
    ],
)
def test_malformed_state_string_maps_are_rejected(tmp_path, payload):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"version": 1, **payload}), encoding="utf-8"
    )

    with pytest.raises(ExchangeStateError, match="invalid"):
        ExchangeStateStore(state_path).load()


@pytest.mark.parametrize(
    "record",
    [
        {"status": "PROTECTED", "stop_order_id": "1001"},
        {"status": "PROTECTED", "stop_order_id": 0},
        {"status": "PROTECTED", "take_profit_order_id": True},
        {"status": "PROTECTED", "stop_client_order_id": ""},
        {"status": "PROTECTED", "stop_price": "100"},
        {"status": "PROTECTED", "take_profit_price": True},
        {"status": "PROTECTED", "notes": "not-a-list"},
        {"status": "PROTECTED", "notes": [1]},
        {"status": "NOT_A_STATUS"},
    ],
)
def test_malformed_persisted_protection_record_blocks_startup(
    tmp_path, record
):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"version": 1, "protection": {"1001": record}}),
        encoding="utf-8",
    )

    with pytest.raises(ExchangeStateError, match="invalid"):
        ExchangeStateStore(state_path).load()


def test_persisted_protection_record_allows_absent_optional_fields(tmp_path):
    state_path = tmp_path / "exchange_state.json"
    state_path.write_text(
        json.dumps({"version": 1, "protection": {"1001": {"status": "PENDING"}}}),
        encoding="utf-8",
    )

    snapshot = ExchangeStateStore(state_path).load()

    assert snapshot.protection["1001"].status is ProtectionStatus.PENDING


def _is_directory_fd(fd: int) -> bool:
    return stat.S_ISDIR(os.fstat(fd).st_mode)


def _fail_directory_fsync(
    monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    real_fsync = exchange_state.os.fsync

    def failing_fsync(fd: int) -> None:
        if _is_directory_fd(fd):
            raise error
        real_fsync(fd)

    monkeypatch.setattr(exchange_state.os, "fsync", failing_fsync)


def test_state_save_fsyncs_parent_directory_after_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "exchange_state.json"
    store = ExchangeStateStore(state_path)
    snapshot = ExchangeStateSnapshot(submissions={"client-1": "SUBMITTED"})
    events: list[str] = []
    real_replace = exchange_state.os.replace
    real_fsync = exchange_state.os.fsync

    def tracked_replace(src: str | Path, dst: str | Path) -> None:
        events.append("replace")
        real_replace(src, dst)

    def tracked_fsync(fd: int) -> None:
        events.append(
            "directory-fsync" if _is_directory_fd(fd) else "file-fsync"
        )
        real_fsync(fd)

    monkeypatch.setattr(exchange_state.os, "replace", tracked_replace)
    monkeypatch.setattr(exchange_state.os, "fsync", tracked_fsync)

    store.save(snapshot)

    assert events == ["file-fsync", "replace", "directory-fsync"]
    assert store.load() == snapshot
    assert [path.name for path in tmp_path.iterdir()] == [state_path.name]


def test_state_save_skips_directory_fsync_when_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "exchange_state.json"
    store = ExchangeStateStore(state_path)
    snapshot = ExchangeStateSnapshot(submissions={"client-1": "SUBMITTED"})
    fsynced_directories: list[bool] = []
    real_fsync = exchange_state.os.fsync

    def tracking_fsync(fd: int) -> None:
        fsynced_directories.append(_is_directory_fd(fd))
        real_fsync(fd)

    monkeypatch.setattr(
        paper_storage, "_directory_fsync_is_supported", lambda: False
    )
    monkeypatch.setattr(exchange_state.os, "fsync", tracking_fsync)

    store.save(snapshot)

    assert fsynced_directories == [False]
    assert store.load() == snapshot


def test_state_save_tolerates_unsupported_directory_fsync_errno(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "exchange_state.json"
    store = ExchangeStateStore(state_path)
    snapshot = ExchangeStateSnapshot(submissions={"client-1": "SUBMITTED"})
    _fail_directory_fsync(
        monkeypatch,
        OSError(errno.EINVAL, "directory fsync not supported here"),
    )

    store.save(snapshot)

    assert store.load() == snapshot
    assert [path.name for path in tmp_path.iterdir()] == [state_path.name]


def test_state_save_reports_real_directory_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_path = tmp_path / "exchange_state.json"
    store = ExchangeStateStore(state_path)
    snapshot = ExchangeStateSnapshot(submissions={"client-1": "SUBMITTED"})
    _fail_directory_fsync(
        monkeypatch,
        OSError(errno.EIO, "simulated directory fsync failure"),
    )

    with pytest.raises(ExchangeStateError, match="could not be written"):
        store.save(snapshot)

    assert store.load() == snapshot
    assert [path.name for path in tmp_path.iterdir()] == [state_path.name]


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
    harness.transport.open_algo_orders = [
        {"algoId": record.stop_order_id, "algoStatus": "NEW"},
        {"algoId": record.take_profit_order_id, "algoStatus": "NEW"},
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
    harness.transport.open_algo_orders = [
        {"algoId": record.stop_order_id, "algoStatus": "NEW"},
        {"algoId": record.take_profit_order_id, "algoStatus": "NEW"},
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


# ---------------------------------------------------------------------------
# Task 37: protective-order recovery
# ---------------------------------------------------------------------------


def _live_btc_position() -> dict:
    return {
        "symbol": "BTCUSDT",
        "positionSide": "BOTH",
        "positionAmt": "2",
        "entryPrice": "100",
        "unRealizedProfit": "0",
    }


def _lose_stop_accept(backend, order):
    """Simulate a lost accept response for the stop-loss leg."""
    record = backend.protection_for(order)
    assert record is not None
    client_order_id = record.stop_client_order_id
    assert client_order_id is not None
    record.stop_order_id = None
    backend._submissions[client_order_id] = "unknown"
    backend._submission_symbols[client_order_id] = order.symbol
    backend._persist()
    return record, client_order_id


def _historical_order(client_order_id: str, status: str) -> dict:
    return {
        "algoId": 987_654,
        "clientAlgoId": client_order_id,
        "algoType": "CONDITIONAL",
        "orderType": "STOP_MARKET",
        "symbol": "BTCUSDT",
        "side": "SELL",
        "positionSide": "BOTH",
        "quantity": "0",
        "algoStatus": status,
        "triggerPrice": "0",
        "closePosition": True,
        "createTime": 1_700_000_000_000,
    }


def test_1_protective_client_ids_are_stable_across_quantity_changes(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade(position_size=2.0))
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None

    before = (
        record.stop_client_order_id,
        record.take_profit_client_order_id,
    )
    # A partial close changes the quantity but must not mint a new id.
    order.quantity = 1.0
    after = (
        harness.backend._protective_client_order_id(order, "SL"),
        harness.backend._protective_client_order_id(order, "TP"),
    )

    assert before == after
    assert record.stop_client_order_id.startswith("MTB-SL-")
    assert record.take_profit_client_order_id.startswith("MTB-TP-")


def test_2_protective_client_ids_are_persisted_before_the_post(tmp_path):
    harness = Harness(tmp_path)
    # The stop-loss submission times out, and no cancellation can confirm
    # anything afterwards, so the leg stays genuinely unresolved.
    harness.transport.protective_error = ExchangeTimeoutError("timeout")
    harness.transport.cancel_error = OrderNotFoundError("-2013")

    order = harness.backend.place_order(_trade())
    assert order is not None

    stored = ExchangeStateStore(harness.state_path).load()
    record = stored.protection[order.order_id]
    assert record.stop_client_order_id is not None
    assert record.take_profit_client_order_id is not None
    # The id was durable before the POST, and the lost answer is unknown.
    assert stored.submissions[record.stop_client_order_id] == "unknown"


def test_3_duplicate_client_order_id_is_not_a_rejection(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.duplicate_protective_once = True

    order = harness.backend.place_order(_trade())

    assert order is not None
    # -4116: the stop already existed, so it is adopted rather than rejected.
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.stop_order_id is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert protection_label(order) == "PROTECTED"
    # And the position was never flattened because of it.
    assert len(harness.transport.market_orders) == 1
    assert harness.backend.entries_blocked_reason is None


def test_4_unknown_submission_survives_a_restart(tmp_path):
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


def test_5_two_missing_lookups_do_not_clear_the_block(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    harness.transport.all_algo_orders = []

    harness.backend.reconcile_positions()
    harness.backend.reconcile_positions()

    assert harness.backend._submissions[client_order_id] == "unknown"
    assert harness.backend.entries_blocked_reason == (
        "protective_order_unresolved"
    )


def test_6_exchange_failures_never_clear_the_block(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    # The algo order history cannot be read, so nothing can be proven.
    harness.transport.all_algo_orders_error = ExchangeTransportError(
        "allAlgoOrders unavailable"
    )

    harness.backend.reconcile_positions()

    assert harness.backend._submissions[client_order_id] == "unknown"
    assert harness.backend.entries_blocked_reason == (
        "protective_order_unresolved"
    )


def test_7_resting_protective_orders_are_adopted(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    record, client_order_id = _lose_stop_accept(harness.backend, order)
    stop_order_id = 1002

    # The stop is still resting on the exchange under its persisted id.
    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders = [
        {
            "algoId": stop_order_id,
            "algoStatus": "NEW",
            "clientAlgoId": client_order_id,
        },
        {
            "algoId": record.take_profit_order_id,
            "algoStatus": "NEW",
            "clientAlgoId": record.take_profit_client_order_id,
        },
    ]

    report = harness.backend.reconcile_positions()

    assert report.unprotected == ()
    assert record.stop_order_id == stop_order_id
    assert record.status is ProtectionStatus.PROTECTED
    assert harness.backend._submissions[client_order_id] == "accepted"
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.unresolved_submissions() == ()


def test_8_confirmed_cancellation_retires_a_leg_safely(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    report = harness.backend.reconcile_positions()

    assert order.order_id in report.closed_locally
    assert harness.backend._submissions[client_order_id] == "neutralised"
    assert harness.backend.entries_blocked_reason is None
    assert any(
        call.get("clientAlgoId") == client_order_id
        for call in harness.transport.cancels
    ), "the leg must be cancelled by its persisted client algo id"


def test_9_orphaned_close_position_orders_are_cancelled(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    # The single-order lookup cannot find the leg; the algo history can.
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    harness.transport.all_algo_orders = [
        _historical_order(client_order_id, "EXPIRED")
    ]

    harness.backend.reconcile_positions()

    assert harness.transport.cancel_all_algo_calls, (
        "a flat symbol must have its remaining algo orders cancelled"
    )
    assert harness.backend._submissions[client_order_id] == "neutralised"
    assert harness.backend.entries_blocked_reason is None


def test_10_unverified_orders_block_only_their_symbol(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.exchange_info_symbols = [
        harness.transport._symbol_entry("BTCUSDT"),
        harness.transport._symbol_entry("ETHUSDT"),
    ]
    order = harness.backend.place_order(_trade())
    assert order is not None
    _record, _client_order_id = _lose_stop_accept(harness.backend, order)

    harness.transport.positions = []
    harness.transport.cancel_error = OrderNotFoundError("-2013")
    harness.transport.all_algo_orders = []

    harness.backend.reconcile_positions()

    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }

    # An unaffected symbol is still tradable.
    eth = harness.backend.place_order(_trade(symbol="ETH"))
    assert eth is not None

    # The affected one stays blocked, without another submission.
    market_calls = len(harness.transport.market_orders)
    blocked = harness.backend.place_order(
        _trade(symbol="BTC", price=101.0, stop_loss=99.0, take_profit=105.0)
    )
    assert blocked is None
    assert harness.backend.last_rejection == "protective_order_unresolved"
    assert len(harness.transport.market_orders) == market_calls


def test_11_confirmed_protection_reconciles_without_interference(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None

    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders = [
        {"algoId": record.stop_order_id, "algoStatus": "NEW"},
        {
            "algoId": record.take_profit_order_id,
            "algoStatus": "NEW",
        },
    ]

    report = harness.backend.reconcile_positions()

    assert report.unprotected == ()
    assert record.status is ProtectionStatus.PROTECTED
    assert harness.transport.cancels == []
    assert harness.transport.cancel_all_calls == []
    assert harness.transport.cancel_all_algo_calls == []
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None


def test_12_missing_protection_still_blocks_its_symbol(tmp_path):
    harness = Harness(tmp_path)
    harness.transport.exchange_info_symbols = [
        harness.transport._symbol_entry("BTCUSDT"),
        harness.transport._symbol_entry("ETHUSDT"),
    ]
    order = harness.backend.place_order(_trade())
    assert order is not None

    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders = []

    report = harness.backend.reconcile_positions()

    assert order.order_id in report.unprotected
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protection_unconfirmed"
    }
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"
    assert harness.backend.place_order(_trade(symbol="ETH")) is not None


def test_13_recovery_block_clears_once_its_position_is_gone(tmp_path):
    harness = Harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None

    harness.transport.positions = [_live_btc_position()]
    harness.transport.open_algo_orders = []
    harness.backend.reconcile_positions()
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protection_unconfirmed"
    }

    # The unprotected position then disappears from the exchange.
    harness.transport.positions = []
    harness.backend.reconcile_positions()

    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None


# ---------------------------------------------------------------------------
# Task 40: protective-order writes are best effort before a POST
# ---------------------------------------------------------------------------


def _flaky_harness(tmp_path, **store_kwargs):
    """Build a backend whose storage fails at the requested saves."""
    store = FlakyStore(tmp_path / "exchange_state.json", **store_kwargs)
    return Harness(tmp_path, store=store)


def test_14_protection_intent_persist_failure_still_submits_both_legs(tmp_path):
    # Save #2 is the protection-intent write just before the first POST.
    harness = _flaky_harness(tmp_path, fail_saves={2})

    order = harness.backend.place_order(_trade())

    assert order is not None
    types = [entry["params"]["type"] for entry in harness.transport.protective_orders]
    assert types == ["STOP_MARKET", "TAKE_PROFIT_MARKET"], (
        "a failed write must never skip an exchange-side protection attempt"
    )
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert protection_label(order) == "PROTECTED"
    # The write failure still blocks new entries, exactly as _persist() does.
    assert harness.backend.entries_blocked_reason == "exchange_state_unwritable"
    # Nothing was flattened: both legs really are resting.
    assert len(harness.transport.market_orders) == 1
    # The later, still-fatal writes carried the protected record to disk.
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.protection[order.order_id].status is ProtectionStatus.PROTECTED
    assert stored.protection[order.order_id].is_confirmed()


@pytest.mark.parametrize("fail_save", [3, 4])
def test_15_leg_ledger_persist_failure_still_submits_the_leg(tmp_path, fail_save):
    # Saves #3 and #4 are the per-leg submission-ledger writes before each
    # protective POST; one failure must not drop either leg.
    harness = _flaky_harness(tmp_path, fail_saves={fail_save})

    order = harness.backend.place_order(_trade())

    assert order is not None
    types = [entry["params"]["type"] for entry in harness.transport.protective_orders]
    assert types == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    assert record.stop_order_id is not None
    assert record.take_profit_order_id is not None
    assert len(harness.transport.market_orders) == 1


def test_16_persistent_persist_failure_keeps_position_tracked_and_blocked(tmp_path):
    # Every write from the protection intent on fails for good.
    harness = _flaky_harness(tmp_path, always_from=2)
    # The stop POST answers -4116 and nothing can verify it: the leg stays
    # unresolved while the take-profit is accepted.
    harness.transport.duplicate_protective_once = True
    harness.transport.algo_order_lookup_error = ExchangeTransportError(
        "algo lookup unavailable"
    )
    harness.transport.all_algo_orders_error = ExchangeTransportError(
        "algo history unavailable"
    )

    with pytest.raises(ExchangeStateError):
        # The entry-final write is intentionally still fatal, so the broken
        # storage surfaces instead of being hidden behind the protection work.
        harness.backend.place_order(_trade())

    (order,) = harness.backend.get_open_positions()
    posts = [
        call
        for call in harness.transport.calls
        if call.method == "POST" and call.url.endswith("/fapi/v1/algoOrder")
    ]
    assert [post.params["type"] for post in posts] == [
        "STOP_MARKET",
        "TAKE_PROFIT_MARKET",
    ], "both protective legs must be attempted despite the write failures"
    assert len(harness.transport.market_orders) == 1, (
        "an unresolved duplicate id must never trigger a flatten"
    )

    # The filled position stays tracked, never PROTECTED and never dropped.
    assert order in harness.backend.get_open_positions()
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert protection_label(order) == "UNCONFIRMED"
    assert record.stop_order_id is None

    # Entries stay blocked for real; that does not depend on the write.
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert harness.backend.entries_blocked_reason is not None
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(symbol="ETH")) is None
    assert len(harness.transport.market_orders) == market_calls


def test_17_confirmation_persist_failure_still_raises(tmp_path):
    # Save #5 is the fatal PROTECTED confirmation write.
    harness = _flaky_harness(tmp_path, fail_saves={5})

    with pytest.raises(ExchangeStateError):
        harness.backend.place_order(_trade())

    assert len(harness.transport.protective_orders) == 2
    # In memory both legs are still confirmed; the failure is never masked.
    (order,) = harness.backend.get_open_positions()
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    # On disk the confirmation never landed, so it is not PROTECTED there.
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.protection[order.order_id].status is ProtectionStatus.PENDING


def test_18_entry_final_persist_failure_still_raises(tmp_path):
    # Save #6 is the fatal entry-final write in _complete_entry().
    harness = _flaky_harness(tmp_path, fail_saves={6})

    with pytest.raises(ExchangeStateError):
        harness.backend.place_order(_trade())

    assert len(harness.transport.protective_orders) == 2
    # The position is tracked and protected in memory; the error surfaces.
    (order,) = harness.backend.get_open_positions()
    record = harness.backend.protection_for(order)
    assert record is not None
    assert record.status is ProtectionStatus.PROTECTED
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.protection[order.order_id].status is ProtectionStatus.PROTECTED


# ---------------------------------------------------------------------------
# Task 42: F1 — a close never claims protection was cancelled on a failure
# ---------------------------------------------------------------------------


def _opened_with_protection(harness):
    """Return the open order and its protective record."""
    order = harness.backend.place_order(_trade())
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None
    return order, record


def test_19_close_with_both_cancellations_failing_claims_nothing(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.cancel_error = ExchangeTransportError("cancel unavailable")

    closed = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.CLOSED_BY_MARKET
    )

    # The close itself stands: the exchange confirmed the reduction.
    assert closed.status is PaperOrderStatus.CLOSED_BY_MARKET
    assert harness.backend.get_open_positions() == ()
    assert len(harness.transport.cancels) == 2

    # Neither leg may be reported as cancelled or forgotten.
    assert "protective_orders_cancelled" not in record.notes
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert any(note.startswith("sl_cancel_failed") for note in record.notes)
    assert any(note.startswith("tp_cancel_failed") for note in record.notes)
    assert harness.backend._submissions[record.stop_client_order_id] == "unknown"
    assert (
        harness.backend._submissions[record.take_profit_client_order_id]
        == "unknown"
    )
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert {
        entry["client_order_id"]
        for entry in harness.backend.unresolved_submissions()
    } == {
        record.stop_client_order_id,
        record.take_profit_client_order_id,
    }

    # The false report is not left in durable state either.
    stored = ExchangeStateStore(harness.state_path).load()
    stored_record = stored.protection[order.order_id]
    assert "protective_orders_cancelled" not in stored_record.notes
    assert stored_record.status is ProtectionStatus.UNCONFIRMED
    assert stored.submissions[record.stop_client_order_id] == "unknown"
    assert stored.submissions[record.take_profit_client_order_id] == "unknown"
    assert stored.symbol_blocks == {"BTCUSDT": "protective_order_unresolved"}


def test_20_stop_cancelled_while_take_profit_cancellation_fails(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.cancel_errors = {
        str(record.take_profit_order_id): ExchangeTransportError(
            "take-profit cancel failed"
        )
    }

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    # The stop's success is kept as its own evidence.
    assert "sl_cancelled" in record.notes
    assert harness.backend._submissions[record.stop_client_order_id] == "accepted"
    # The failed take-profit is neither called cancelled nor forgotten.
    assert "tp_cancelled" not in record.notes
    assert "protective_orders_cancelled" not in record.notes
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert any(note.startswith("tp_cancel_failed") for note in record.notes)
    assert (
        harness.backend._submissions[record.take_profit_client_order_id]
        == "unknown"
    )
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }


def test_21_take_profit_cancelled_while_stop_cancellation_fails(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.cancel_errors = {
        str(record.stop_order_id): ExchangeTransportError("stop cancel failed")
    }

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    assert "tp_cancelled" in record.notes
    assert (
        harness.backend._submissions[record.take_profit_client_order_id]
        == "accepted"
    )
    assert "sl_cancelled" not in record.notes
    assert "protective_orders_cancelled" not in record.notes
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert any(note.startswith("sl_cancel_failed") for note in record.notes)
    assert harness.backend._submissions[record.stop_client_order_id] == "unknown"
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }


def test_22_failed_cancellation_survives_restart_and_blocks_the_symbol(
    tmp_path,
):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.cancel_errors = {
        str(record.stop_order_id): ExchangeTransportError("stop cancel failed")
    }
    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    restarted = harness.new_backend()

    assert restarted.get_open_positions() == ()
    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert restarted.entries_blocked_reason == "protective_order_unresolved"
    assert {
        entry["client_order_id"] for entry in restarted.unresolved_submissions()
    } == {record.stop_client_order_id}

    # A new entry on that symbol is refused before anything is submitted.
    market_calls = len(harness.transport.market_orders)
    blocked = restarted.place_order(
        _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
    )
    assert blocked is None
    assert restarted.last_rejection == "protective_order_unresolved"
    assert len(harness.transport.market_orders) == market_calls

    # Once the exchange confirms the cancellation, recovery clears the block.
    harness.transport.cancel_errors = {}
    harness.transport.open_algo_orders = []
    harness.transport.all_algo_orders = []
    restarted.startup_reconcile()

    assert restarted.symbol_entry_blocks == {}
    assert restarted.entries_blocked_reason is None
    assert restarted._submissions[record.stop_client_order_id] == "neutralised"
    assert restarted.unresolved_submissions() == ()
    assert (
        restarted.place_order(_trade(price=101.0, stop_loss=99.0, take_profit=105.0))
        is not None
    )


def test_23_both_cancellations_succeed_and_each_leg_is_recorded(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)

    closed = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.TAKEN_PROFIT
    )

    assert closed.status is PaperOrderStatus.TAKEN_PROFIT
    assert closed.exit_price == pytest.approx(100.0)
    assert harness.backend.get_open_positions() == ()
    assert len(harness.transport.cancels) == 2
    # Successful protection stays successful; only the legs are recorded.
    assert record.status is ProtectionStatus.PROTECTED
    assert "sl_cancelled" in record.notes
    assert "tp_cancelled" in record.notes
    assert record.notes.count("protective_orders_cancelled") == 1
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None
    assert harness.backend.unresolved_submissions() == ()

    stored = ExchangeStateStore(harness.state_path).load()
    stored_record = stored.protection[order.order_id]
    assert stored_record.status is ProtectionStatus.PROTECTED
    assert "sl_cancelled" in stored_record.notes
    assert "tp_cancelled" in stored_record.notes
    assert stored_record.notes.count("protective_orders_cancelled") == 1


# ---------------------------------------------------------------------------
# Task 43: F1 recovery gaps D1 (order-not-found) and D2 (no client id)
# ---------------------------------------------------------------------------


def test_24_order_not_found_neutralises_an_unresolved_leg(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    # The accept response was lost before the ledger learned the outcome.
    harness.backend._submissions[record.stop_client_order_id] = "submitting"
    harness.transport.cancel_errors = {
        str(record.stop_order_id): OrderNotFoundError("order does not exist")
    }

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    # An explicit -2013 is positive evidence of absence, so the leg is
    # retired instead of being left unresolved forever.
    assert "sl_cancel_not_found" in record.notes
    assert not any(note.startswith("sl_cancel_failed") for note in record.notes)
    assert harness.backend._submissions[record.stop_client_order_id] == "neutralised"
    assert harness.backend.unresolved_submissions() == ()
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None
    assert record.notes.count("protective_orders_cancelled") == 1

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.submissions[record.stop_client_order_id] == "neutralised"
    assert stored.symbol_blocks == {}


def test_25_restart_recovery_retires_a_leg_the_exchange_says_is_absent(
    tmp_path,
):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.cancel_errors = {
        str(record.stop_order_id): ExchangeTransportError("stop cancel failed")
    }
    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    restarted = harness.new_backend()
    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert restarted._submissions[record.stop_client_order_id] == "unknown"

    # After the restart the Algo Service answers that the conditional order
    # does not exist at all. Recovery must settle the leg instead of
    # blocking the symbol forever. The lookup uses the exchange id, which
    # makes the -2013 answer positive evidence of absence.
    harness.transport.cancel_errors = {
        str(record.stop_order_id): OrderNotFoundError("order does not exist")
    }
    harness.transport.open_algo_orders = []
    harness.transport.all_algo_orders = []
    restarted.startup_reconcile()

    assert restarted._submissions[record.stop_client_order_id] == "neutralised"
    assert restarted.unresolved_submissions() == ()
    assert restarted.symbol_entry_blocks == {}
    assert restarted.entries_blocked_reason is None
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.submissions[record.stop_client_order_id] == "neutralised"
    assert stored.symbol_blocks == {}

    assert (
        restarted.place_order(
            _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
        )
        is not None
    )


def test_26_legacy_leg_without_client_id_cannot_clear_the_block_unverified(
    tmp_path,
):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    stop_order_id = record.stop_order_id
    # A persisted record that only carries the exchange id for the stop: no
    # ledger entry can describe this leg at all.
    harness.backend._submissions.pop(record.stop_client_order_id)
    harness.backend._submission_symbols.pop(record.stop_client_order_id, None)
    record.stop_client_order_id = None
    harness.backend._persist()
    harness.transport.cancel_errors = {
        str(stop_order_id): ExchangeTransportError("stop cancel failed")
    }

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    assert any(note.startswith("sl_cancel_failed") for note in record.notes)
    assert "sl_cancelled" not in record.notes
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    # Nothing about this leg is tracked in the submission ledger.
    assert harness.backend.unresolved_submissions() == ()

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.protection[order.order_id].stop_client_order_id is None
    assert stored.symbol_blocks == {"BTCUSDT": "protective_order_unresolved"}

    # Restarting while the exchange still refuses to cancel the leg must
    # never clear the block: no evidence says the order is gone.
    restarted = harness.new_backend()
    restarted.startup_reconcile()

    assert restarted.unresolved_submissions() == ()
    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert restarted.entries_blocked_reason == "protective_order_unresolved"

    market_calls = len(harness.transport.market_orders)
    blocked = restarted.place_order(
        _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
    )
    assert blocked is None
    assert restarted.last_rejection == "protective_order_unresolved"
    assert len(harness.transport.market_orders) == market_calls

    # Only positive evidence that the exchange order is inactive or absent
    # releases the symbol.
    harness.transport.cancel_errors = {}
    restarted.startup_reconcile()

    assert restarted.symbol_entry_blocks == {}
    assert restarted.entries_blocked_reason is None
    assert "sl_cancelled" in restarted.protection_for(order).notes
    assert (
        restarted.place_order(
            _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
        )
        is not None
    )


# ---------------------------------------------------------------------------
# Task F4: combined fix
#
# F4a  -2011 is a "no such order" answer, but a client id alone is not proof;
#      the order history decides.
# F4b  An unanswered close is attributed to its symbol and is settled once the
#      position is flat and nothing rests.
# F4c  A protective timeout is resolved through the order history, never read
#      as a rejection just because a single lookup missed.
# ---------------------------------------------------------------------------


def test_f4a_2011_cancel_with_history_canceled_neutralises_the_leg(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    stop_client_id = record.stop_client_order_id
    # The accept response was lost: the leg is known only by its client id.
    record.stop_order_id = None
    harness.backend._submissions[stop_client_id] = "submitting"
    harness.transport.cancel_payloads = {
        stop_client_id: {"code": -2011, "msg": "Unknown order sent."}
    }
    harness.transport.all_algo_orders = [
        _historical_order(stop_client_id, "CANCELED")
    ]

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    # -2011 is absence, but a client id whose accept was never seen cannot be
    # retired on absence alone: D1 keeps the ledger entry unresolved.
    assert harness.backend._submissions[stop_client_id] == "submitting"
    assert "sl_cancel_not_found" in record.notes
    assert not any(note.startswith("sl_cancel_failed") for note in record.notes)

    # The algo order history proves the leg is CANCELED, so recovery settles
    # it and releases the symbol.
    harness.transport.positions = []
    harness.backend.reconcile_positions()

    assert harness.backend._submissions[stop_client_id] == "neutralised"
    assert harness.backend.unresolved_submissions() == ()
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None


def test_f4a_client_id_only_2011_with_empty_history_stays_unresolved(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    stop_client_id = record.stop_client_order_id
    record.stop_order_id = None
    harness.backend._submissions[stop_client_id] = "submitting"
    harness.transport.cancel_payloads = {
        stop_client_id: {"code": -2011, "msg": "Unknown order sent."}
    }
    # No history entry can confirm the outcome of this leg.
    harness.transport.all_algo_orders = []
    harness.transport.all_orders = []

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)
    harness.transport.positions = []
    harness.backend.reconcile_positions()

    assert harness.backend._submissions[stop_client_id] == "submitting"
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert harness.backend.entries_blocked_reason == "protective_order_unresolved"
    market_calls = len(harness.transport.market_orders)
    assert (
        harness.backend.place_order(
            _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
        )
        is None
    )
    assert harness.backend.last_rejection == "protective_order_unresolved"
    assert len(harness.transport.market_orders) == market_calls


class _FlattenCloseTimeout(RecordsTransport):
    """Accept the entry, then time out on the flatten's close submission."""

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        if method == "POST" and url.endswith("/fapi/v1/order") and self.market_orders:
            raise ExchangeTimeoutError("close timeout")
        return super().request(method, url, params, headers, timeout)


def test_f4b_timed_out_close_settles_when_flat_and_releases_entries(tmp_path):
    harness = Harness(tmp_path)
    harness.transport = _FlattenCloseTimeout()
    harness.backend = harness.new_backend()
    # The stop is explicitly rejected, so the existing flatten path runs.
    harness.transport.protective_error = OrderRejectedError("stop rejected")

    order = harness.backend.place_order(_trade())

    assert order is not None
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"
    assert any(note.startswith("flatten_failed") for note in order.notes)
    assert harness.backend.get_open_positions() == (order,)

    # The unanswered close is attributed to its symbol, so it can be
    # reconciled instead of blocking every entry forever.
    close_entries = [
        entry
        for entry in harness.backend.unresolved_submissions()
        if entry["client_order_id"].startswith("MTB-CLOSE-")
    ]
    assert len(close_entries) == 1
    assert close_entries[0]["symbol"] == "BTCUSDT"

    # The exchange has no position and nothing resting: the close cannot act.
    harness.transport.positions = []
    harness.transport.open_orders = []
    harness.transport.open_algo_orders = []
    harness.backend.reconcile_positions()

    assert harness.backend.unresolved_submissions() == ()
    assert harness.backend._pending_close == {}
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None
    assert order.status is PaperOrderStatus.CLOSED_BY_MARKET


def test_f4c_protective_timeout_without_evidence_keeps_the_position(tmp_path):
    harness = Harness(tmp_path)
    # The stop POST times out; neither the lookup nor the history can say
    # what happened to it.
    harness.transport.protective_error = ExchangeTimeoutError("timeout")

    order = harness.backend.place_order(_trade())

    assert order is not None
    # Only the entry was ever sent: no flatten market order.
    assert len(harness.transport.market_orders) == 1
    assert harness.backend.get_open_positions() == (order,)
    assert order.status is PaperOrderStatus.OPEN
    assert "flattened_unprotected" not in order.notes
    assert "protection_failure=protective_order_unresolved" in order.notes

    record = harness.backend.protection_for(order)
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert harness.backend.entries_blocked_reason == "protective_order_unresolved"
    unresolved = {
        entry["client_order_id"]
        for entry in harness.backend.unresolved_submissions()
    }
    assert record.stop_client_order_id in unresolved


class _ProtectiveTimeoutWithHistory(RecordsTransport):
    """Every protective POST times out after the order was accepted."""

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        if method == "POST" and url.endswith("/fapi/v1/algoOrder"):
            self.all_algo_orders.append(
                {
                    "algoId": self._next_id(),
                    "clientAlgoId": params["clientAlgoId"],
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
            )
            raise ExchangeTimeoutError("timeout after the order was accepted")
        return super().request(method, url, params, headers, timeout)


def test_f4c_protective_timeout_adopts_a_resting_order_from_history(tmp_path):
    harness = Harness(tmp_path)
    harness.transport = _ProtectiveTimeoutWithHistory()
    harness.backend = harness.new_backend()

    order = harness.backend.place_order(_trade())

    assert order is not None
    record = harness.backend.protection_for(order)
    # The history proves both legs are resting, so they are adopted instead
    # of being reported unresolved.
    assert record.status is ProtectionStatus.PROTECTED
    assert protection_label(order) == "PROTECTED"
    assert record.stop_order_id is not None
    assert record.take_profit_order_id is not None
    # Nothing was re-submitted and nothing was flattened.
    assert len(harness.transport.market_orders) == 1
    assert harness.transport.protective_orders == []
    assert harness.backend.get_open_positions() == (order,)
    assert harness.backend.unresolved_submissions() == ()
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None


# ---------------------------------------------------------------------------
# Task F5: D1 (stale pending close) and D2 (false cancellation claim)
# ---------------------------------------------------------------------------


def _resting_regular_order(client_order_id: str) -> dict:
    """Return one unrelated resting regular order on BTCUSDT."""
    return {
        "orderId": 555_001,
        "clientOrderId": client_order_id,
        "symbol": "BTCUSDT",
        "side": "SELL",
        "positionSide": "BOTH",
        "type": "LIMIT",
        "status": "NEW",
        "origQty": "1",
        "executedQty": "0",
        "avgPrice": "0",
        "price": "110",
        "time": 1_700_000_000_000,
    }


def test_f5_d1_retired_close_clears_its_pending_close_across_restart(tmp_path):
    # A close times out, and while it is unanswered another order still rests
    # on the symbol, so F4b settlement is correctly unavailable.
    harness = Harness(tmp_path)
    harness.transport = _FlattenCloseTimeout()
    harness.backend = harness.new_backend()
    harness.transport.protective_error = OrderRejectedError("stop rejected")

    order = harness.backend.place_order(_trade())

    assert order is not None
    assert harness.backend._pending_close != {}
    (pending_close_id,) = harness.backend._pending_close.values()
    assert pending_close_id.startswith("MTB-CLOSE-")

    harness.transport.positions = []
    harness.transport.open_orders = [
        _resting_regular_order("UNRELATED-RESTING-ORDER")
    ]
    harness.backend.reconcile_positions()

    # The position is gone locally, and recovery positively cancelled the
    # close order through its client id, so the ledger entry is neutralised.
    assert order.status is PaperOrderStatus.CLOSED_BY_MARKET
    assert harness.backend._submissions[pending_close_id] == "neutralised"
    # D1: the retired close must not keep a pending-close entry around.
    assert harness.backend._pending_close == {}
    assert harness.backend.unresolved_submissions() == ()
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.pending_close == {}
    assert stored.submissions[pending_close_id] == "neutralised"

    # A restart must not resurrect the retired close.
    restarted = harness.new_backend()
    assert restarted._pending_close == {}
    assert restarted.unresolved_submissions() == ()
    assert restarted.entries_blocked_reason is None


def test_f5_d1_unverified_close_keeps_its_pending_close(tmp_path):
    # The same timed-out close, but the cancellation of its client id answers
    # -2011 and no history entry exists: there is no positive evidence, so
    # neither the ledger entry nor the pending close may be cleared.
    harness = Harness(tmp_path)
    harness.transport = _FlattenCloseTimeout()
    harness.backend = harness.new_backend()
    harness.transport.protective_error = OrderRejectedError("stop rejected")

    order = harness.backend.place_order(_trade())

    assert order is not None
    (pending_close_id,) = harness.backend._pending_close.values()
    harness.transport.positions = []
    harness.transport.open_orders = [
        _resting_regular_order("UNRELATED-RESTING-ORDER")
    ]
    harness.transport.cancel_payloads = {
        pending_close_id: {"code": -2011, "msg": "Unknown order sent."}
    }
    harness.transport.all_orders = []
    harness.backend.reconcile_positions()

    # No terminal evidence: the close stays unresolved and keep its pending
    # entry, so no second close can be sent from a stale-looking state.
    assert harness.backend._submissions[pending_close_id] == "unknown"
    assert harness.backend._pending_close == {
        order.order_id: pending_close_id
    }

    restarted = harness.new_backend()
    assert restarted._pending_close == {
        order.order_id: pending_close_id
    }

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.pending_close == {order.order_id: pending_close_id}


def test_f5_d2_client_id_only_not_found_never_claims_cancellation(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    stop_client_id = record.stop_client_order_id
    take_profit_client_id = record.take_profit_client_order_id
    # Both accepts were lost, so neither leg has an exchange id. A client id
    # alone can never make a -2011 answer proof of absence.
    record.stop_order_id = None
    record.take_profit_order_id = None
    harness.backend._submissions[stop_client_id] = "submitting"
    harness.backend._submissions[take_profit_client_id] = "submitting"
    harness.backend._persist()
    harness.transport.cancel_payloads = {
        stop_client_id: {"code": -2011, "msg": "Unknown order sent."},
        take_profit_client_id: {"code": -2011, "msg": "Unknown order sent."},
    }

    harness.backend.close_order(order, 104.0, PaperOrderStatus.CLOSED_MANUAL)

    # The close itself stands, but no cancellation is claimed for either leg.
    assert harness.backend.get_open_positions() == ()
    assert "protective_orders_cancelled" not in record.notes
    assert "sl_cancelled" not in record.notes
    assert "tp_cancelled" not in record.notes
    # The -2011 answer is recorded as informational, never as proof.
    assert "sl_cancel_not_found" in record.notes
    assert any(note.startswith("sl_cancel_unverified") for note in record.notes)
    assert any(note.startswith("tp_cancel_unverified") for note in record.notes)
    assert record.status is ProtectionStatus.UNCONFIRMED
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    # The unresolved state each leg already had is preserved, never settled.
    assert harness.backend._submissions[stop_client_id] == "submitting"
    assert harness.backend._submissions[take_profit_client_id] == "submitting"
    assert {
        entry["client_order_id"]
        for entry in harness.backend.unresolved_submissions()
    } == {stop_client_id, take_profit_client_id}

    # Neither the false claim nor the wrong ledger state is persisted.
    stored = ExchangeStateStore(harness.state_path).load()
    stored_record = stored.protection[order.order_id]
    assert "protective_orders_cancelled" not in stored_record.notes
    assert stored_record.status is ProtectionStatus.UNCONFIRMED
    assert stored.submissions[stop_client_id] == "submitting"
    assert stored.submissions[take_profit_client_id] == "submitting"
    assert stored.symbol_blocks == {"BTCUSDT": "protective_order_unresolved"}

    # Restart recovery cannot release the symbol without positive evidence.
    restarted = harness.new_backend()
    restarted.startup_reconcile()

    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "protective_order_unresolved"
    }
    assert restarted.entries_blocked_reason == "protective_order_unresolved"
    assert {
        entry["client_order_id"] for entry in restarted.unresolved_submissions()
    } == {stop_client_id, take_profit_client_id}
    market_calls = len(harness.transport.market_orders)
    assert (
        restarted.place_order(
            _trade(price=101.0, stop_loss=99.0, take_profit=105.0)
        )
        is None
    )
    assert restarted.last_rejection == "protective_order_unresolved"
    assert len(harness.transport.market_orders) == market_calls


# ---------------------------------------------------------------------------
# Task F7: exchange quantity and position safety
# ---------------------------------------------------------------------------


class _HedgeTransport(RecordsTransport):
    """Fake transport that reports hedge (dual-side) position mode."""

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        path = url.split("testnet.binancefuture.com", 1)[-1]
        if path == "/fapi/v1/positionSide/dual":
            self.calls.append(
                SimpleNamespace(
                    method=method, url=url, params=dict(params), headers=dict(headers)
                )
            )
            return _response({"dualSidePosition": True})
        return super().request(method, url, params, headers, timeout)


def _hedge_harness(tmp_path) -> Harness:
    """Return a harness whose exchange reports hedge position mode."""
    harness = Harness(tmp_path)
    harness.transport = _HedgeTransport()
    harness.backend = harness.new_backend()
    return harness


def _live_position(
    *,
    symbol: str = "BTCUSDT",
    position_side: str = "BOTH",
    amount: str = "2",
    entry_price: str = "100",
) -> dict:
    """Return one non-zero exchange position payload."""
    return {
        "symbol": symbol,
        "positionSide": position_side,
        "positionAmt": amount,
        "entryPrice": entry_price,
        "unRealizedProfit": "0",
    }


def _resting_protection(harness, record) -> None:
    """Report both protective legs resting, so only quantity is in play."""
    harness.transport.open_algo_orders = [
        {"algoId": record.stop_order_id, "algoStatus": "NEW"},
        {"algoId": record.take_profit_order_id, "algoStatus": "NEW"},
    ]


def _allow_eth_symbols(harness) -> None:
    """Let the fake exchange answer exchange info for BTC and ETH."""
    harness.transport.exchange_info_symbols = [
        harness.transport._symbol_entry("BTCUSDT"),
        harness.transport._symbol_entry("ETHUSDT"),
    ]


def test_f7_a1_local_quantity_below_exchange_keeps_the_residual_protected(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    # The exchange really holds 3 while the local record says 2.
    harness.transport.positions = [_live_position(amount="3")]
    _resting_protection(harness, record)

    report = harness.backend.reconcile_positions()

    assert report.quantity_mismatches == (order.order_id,)
    assert harness.backend.symbol_entry_blocks == {"BTCUSDT": "quantity_mismatch"}
    assert any(
        note.startswith("quantity_divergence") for note in order.notes
    )

    # Closing the local quantity is not proof the exposure is gone.
    result = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.CLOSED_MANUAL
    )

    assert result.status is PaperOrderStatus.OPEN
    assert harness.backend.get_open_positions() == (order,)
    assert result.quantity == pytest.approx(3.0)
    assert any(
        note.startswith("close_residual_exposure=") for note in result.notes
    )
    # Protection was never cancelled over an exposure that still exists.
    assert harness.transport.cancels == []
    assert record.status is ProtectionStatus.PROTECTED
    assert harness.backend.symbol_entry_blocks == {"BTCUSDT": "quantity_mismatch"}

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "quantity_mismatch"}


def test_f7_a2_quantity_divergence_blocks_new_entries(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.positions = [_live_position(amount="3")]
    _resting_protection(harness, record)
    harness.backend.reconcile_positions()

    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "quantity_mismatch"
    assert len(harness.transport.market_orders) == market_calls


def test_f7_a3_hedge_close_is_capped_at_the_exchange_quantity(tmp_path):
    harness = _hedge_harness(tmp_path)
    order = harness.backend.place_order(_trade(position_size=2.0))
    assert order is not None
    record = harness.backend.protection_for(order)
    assert record is not None

    # The exchange holds only one unit: a close of two would reverse.
    harness.transport.positions = [
        _live_position(position_side="LONG", amount="1")
    ]
    _resting_protection(harness, record)
    report = harness.backend.reconcile_positions()
    assert order.order_id in report.quantity_mismatches

    result = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.CLOSED_MANUAL
    )

    close_params = harness.transport.market_orders[-1]["params"]
    assert close_params["quantity"] == "1"
    assert "reduceOnly" not in close_params
    # Only the exchange-confirmed unit was reduced; the rest stays tracked.
    assert result.status is PaperOrderStatus.OPEN
    assert result.quantity == pytest.approx(1.0)
    assert harness.transport.cancels == []
    assert any(note.startswith("close_quantity_capped") for note in result.notes)


def test_f7_a4_hedge_close_refuses_when_the_exchange_holds_nothing(tmp_path):
    harness = _hedge_harness(tmp_path)
    order = harness.backend.place_order(_trade())
    assert order is not None
    harness.transport.positions = []

    with pytest.raises(ValueError):
        harness.backend.close_order(
            order, 104.0, PaperOrderStatus.CLOSED_MANUAL
        )

    # Only the entry was ever sent; nothing was closed or cancelled.
    assert len(harness.transport.market_orders) == 1
    assert harness.transport.cancels == []
    assert harness.backend.get_open_positions() == (order,)
    assert harness.backend.symbol_entry_blocks == {"BTCUSDT": "quantity_mismatch"}


def test_f7_a5_one_way_close_never_claims_more_than_the_exchange_holds(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)
    harness.transport.positions = [_live_position(amount="1")]
    _resting_protection(harness, record)
    harness.backend.reconcile_positions()

    result = harness.backend.close_order(
        order, 104.0, PaperOrderStatus.CLOSED_MANUAL
    )

    # One-way closes stay reduce-only, so the exchange bounds the reduction.
    assert harness.transport.market_orders[-1]["params"]["reduceOnly"] == "true"
    # The post-close read still reports one unit: never recorded as closed.
    assert result.status is PaperOrderStatus.OPEN
    assert result.quantity == pytest.approx(1.0)
    assert harness.transport.cancels == []


def test_f7_a6_quantity_block_releases_when_the_sizes_agree_again(tmp_path):
    harness = Harness(tmp_path)
    _order, record = _opened_with_protection(harness)
    harness.transport.positions = [_live_position(amount="3")]
    _resting_protection(harness, record)
    harness.backend.reconcile_positions()
    assert harness.backend.symbol_entry_blocks == {"BTCUSDT": "quantity_mismatch"}

    harness.transport.positions = [_live_position(amount="2")]
    harness.backend.reconcile_positions()

    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None


def test_f7_b_untracked_position_blocks_entries_and_is_never_adopted(tmp_path):
    harness = Harness(tmp_path)
    _allow_eth_symbols(harness)
    harness.transport.positions = [
        _live_position(symbol="ETHUSDT", amount="5", entry_price="2000")
    ]

    report = harness.backend.reconcile_positions()

    assert report.untracked_symbols == ("ETHUSDT",)
    assert harness.backend.get_open_positions() == ()
    assert harness.backend.symbol_entry_blocks == {"ETHUSDT": "untracked_position"}

    market_calls = len(harness.transport.market_orders)
    trade = _trade(
        symbol="ETH",
        price=2000.0,
        position_size=1.0,
        stop_loss=1980.0,
        take_profit=2040.0,
    )
    assert harness.backend.place_order(trade) is None
    assert harness.backend.last_rejection == "untracked_position"
    assert len(harness.transport.market_orders) == market_calls


def test_f7_b_untracked_block_survives_a_restart(tmp_path):
    harness = Harness(tmp_path)
    _allow_eth_symbols(harness)
    harness.transport.positions = [
        _live_position(symbol="ETHUSDT", amount="5", entry_price="2000")
    ]
    harness.backend.reconcile_positions()

    restarted = harness.new_backend()

    assert restarted.symbol_entry_blocks == {"ETHUSDT": "untracked_position"}
    assert restarted.get_open_positions() == ()
    trade = _trade(
        symbol="ETH",
        price=2000.0,
        position_size=1.0,
        stop_loss=1980.0,
        take_profit=2040.0,
    )
    assert restarted.place_order(trade) is None
    assert restarted.last_rejection == "untracked_position"


def test_f7_b_block_releases_only_after_the_exposure_is_verified_gone(tmp_path):
    harness = Harness(tmp_path)
    _allow_eth_symbols(harness)
    harness.transport.positions = [
        _live_position(symbol="ETHUSDT", amount="5", entry_price="2000")
    ]
    harness.backend.reconcile_positions()
    assert harness.backend.symbol_entry_blocks == {"ETHUSDT": "untracked_position"}

    # Still present: a second reconciliation never releases the block.
    harness.backend.reconcile_positions()
    assert harness.backend.symbol_entry_blocks == {"ETHUSDT": "untracked_position"}

    # The exchange now reports no such position, which is positive evidence.
    harness.transport.positions = []
    harness.backend.reconcile_positions()
    assert harness.backend.symbol_entry_blocks == {}
    assert harness.backend.entries_blocked_reason is None

    trade = _trade(
        symbol="ETH",
        price=2000.0,
        position_size=1.0,
        stop_loss=1980.0,
        take_profit=2040.0,
    )
    assert harness.backend.place_order(trade) is not None


def test_f7_c_second_entry_on_the_same_position_key_is_refused(tmp_path):
    harness = Harness(tmp_path)
    assert harness.backend.place_order(_trade(position_size=2.0)) is not None

    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=1.0)) is None

    assert harness.backend.last_rejection == "position_already_open"
    assert len(harness.transport.market_orders) == market_calls
    assert len(harness.backend.get_open_positions()) == 1


def test_f7_c_hedge_allows_the_opposite_side_but_not_the_same_side(tmp_path):
    harness = _hedge_harness(tmp_path)
    assert harness.backend.place_order(_trade(position_size=2.0)) is not None

    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "position_already_open"

    short = _trade(side="SHORT", position_size=1.0)
    assert harness.backend.place_order(short) is not None
    assert len(harness.backend.get_open_positions()) == 2


def test_f7_c_shared_position_key_close_is_refused_without_an_order(tmp_path):
    harness = Harness(tmp_path)
    order, record = _opened_with_protection(harness)

    # Simulate legacy state: two local records claim one exchange position.
    duplicate = copy.deepcopy(order)
    duplicate.order_id = "BINANCE-9999"
    harness.backend._open[duplicate.order_id] = duplicate
    harness.backend._protection[duplicate.order_id] = copy.deepcopy(record)
    harness.backend._persist()

    harness.transport.positions = [_live_position(amount="2")]
    _resting_protection(harness, record)
    harness.backend.reconcile_positions()

    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }

    market_calls = len(harness.transport.market_orders)
    with pytest.raises(ValueError):
        harness.backend.close_order(
            order, 104.0, PaperOrderStatus.CLOSED_MANUAL
        )
    assert len(harness.transport.market_orders) == market_calls
    # No duplicate protective order was placed either.
    assert len(harness.transport.protective_orders) == 2
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }


def test_f7_a7_flatten_with_residual_exposure_is_never_reported_as_flattened(tmp_path):
    harness = Harness(tmp_path)
    # The exchange holds more than the bot is about to close.
    harness.transport.positions = [_live_position(amount="3")]
    harness.transport.protective_error = OrderRejectedError("stop rejected")

    order = harness.backend.place_order(_trade(position_size=2.0))

    assert order is not None
    assert "flattened_unprotected" not in order.notes
    assert "flatten_residual_exposure" in order.notes
    # The remaining exposure is still tracked, still unprotected, and the
    # account keeps refusing new entries.
    assert harness.backend.get_open_positions() == (order,)
    assert harness.backend.entries_blocked_reason == "protection_unconfirmed"
    assert harness.transport.cancels == []


# ---------------------------------------------------------------------------
# D-F7-1 / D-F7-2: adoption invariant and fail-closed reconciliation
# ---------------------------------------------------------------------------


class _TogglePositions(RecordsTransport):
    """Fake transport whose position listing can be switched off."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_position_reads = False
        self.position_reads = 0

    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        path = url.split("testnet.binancefuture.com", 1)[-1]
        if path == "/fapi/v3/positionRisk":
            self.position_reads += 1
            if self.fail_position_reads:
                raise ExchangeTransportError("positionRisk unavailable")
        return super().request(method, url, params, headers, timeout)


def _toggle_harness(tmp_path) -> Harness:
    """Return a harness whose position listing can be made to fail."""
    harness = Harness(tmp_path)
    harness.transport = _TogglePositions()
    harness.backend = harness.new_backend()
    return harness


def _filled_lookup(
    client_order_id: str,
    *,
    side: str = "BUY",
    position_side: str = "BOTH",
    quantity: str = "1",
    order_id: int = 22222,
) -> dict:
    """Return a FILLED order payload for one client order id."""
    return {
        "orderId": order_id,
        "clientOrderId": client_order_id,
        "symbol": "BTCUSDT",
        "side": side,
        "positionSide": position_side,
        "type": "MARKET",
        "status": "FILLED",
        "origQty": quantity,
        "executedQty": quantity,
        "avgPrice": "100",
        "time": 1_700_000_000_000,
    }


def test_f7_d1_timed_out_entry_is_not_adopted_when_the_key_is_occupied(tmp_path):
    harness = Harness(tmp_path)
    trade_b = _trade(position_size=1.0)
    harness.transport.market_error = ExchangeTimeoutError("network failure")
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.place_order(trade_b)
    pending_b = next(iter(harness.backend._pending_entries))
    assert harness.backend._submissions[pending_b] == "unknown"

    first = harness.backend.place_order(_trade(position_size=2.0))
    assert first is not None
    assert len(harness.transport.protective_orders) == 2

    # The retry discovers the earlier fill.
    harness.transport.order_lookup[pending_b] = _filled_lookup(pending_b)
    market_calls = len(harness.transport.market_orders)
    adopted = harness.backend.place_order(trade_b)

    assert adopted is None
    assert harness.backend.last_rejection == "position_already_open"
    # Nothing was adopted, no market order was sent and no second pair of
    # protective legs exists.
    assert [o.order_id for o in harness.backend.get_open_positions()] == [
        first.order_id
    ]
    assert len(harness.transport.market_orders) == market_calls
    assert len(harness.transport.protective_orders) == 2
    # Existing protection is untouched: nothing cancelled, nothing closed.
    assert harness.transport.cancels == []
    # The evidence stays unresolved and the symbol stays blocked.
    assert harness.backend._submissions[pending_b] == "unknown"
    assert pending_b in harness.backend._pending_entries
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.submissions[pending_b] == "unknown"
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}
    # And a fresh entry is refused for the same reason.
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert harness.backend.last_rejection == "duplicate_position_key"


def test_f7_d1_startup_reconcile_does_not_adopt_a_second_record_for_the_key(
    tmp_path,
):
    harness = Harness(tmp_path)
    trade_b = _trade(position_size=1.0)
    harness.transport.market_error = ExchangeTimeoutError("network failure")
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.place_order(trade_b)
    pending_b = next(iter(harness.backend._pending_entries))

    first = harness.backend.place_order(_trade(position_size=2.0))
    assert first is not None
    first_record = harness.backend.protection_for(first)
    assert first_record is not None
    assert len(harness.transport.protective_orders) == 2

    harness.transport.order_lookup[pending_b] = _filled_lookup(pending_b)
    harness.transport.positions = [_live_position(amount="2")]
    _resting_protection(harness, first_record)

    restarted = harness.new_backend()
    report = restarted.startup_reconcile()

    assert report.adopted == ()
    assert [o.order_id for o in restarted.get_open_positions()] == [
        first.order_id
    ]
    # No second STOP/TP pair was submitted.
    assert len(harness.transport.protective_orders) == 2
    assert harness.transport.cancels == []
    # The unresolved evidence is retained across the restart.
    assert restarted._submissions[pending_b] == "unknown"
    assert pending_b in restarted._pending_entries
    # The duplicate block survives the reconciliation that follows adoption.
    assert restarted.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    assert restarted.place_order(_trade(position_size=0.5)) is None
    assert restarted.last_rejection == "duplicate_position_key"


def test_f7_d1_opposite_hedge_side_is_still_adopted(tmp_path):
    harness = _hedge_harness(tmp_path)
    trade_b = _trade(side="SHORT", position_size=1.0)
    harness.transport.market_error = ExchangeTimeoutError("network failure")
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.place_order(trade_b)
    pending_b = next(iter(harness.backend._pending_entries))

    long_order = harness.backend.place_order(_trade(side="LONG", position_size=2.0))
    assert long_order is not None

    # The SHORT fill owns its own key, so it is adopted normally.
    harness.transport.order_lookup[pending_b] = _filled_lookup(
        pending_b,
        side="SELL",
        position_side="SHORT",
        order_id=22223,
    )
    adopted = harness.backend.place_order(trade_b)

    assert adopted is not None
    assert adopted.side is PaperOrderSide.SHORT
    assert len(harness.backend.get_open_positions()) == 2
    assert len(harness.transport.protective_orders) == 4
    assert harness.backend.symbol_entry_blocks == {}


def test_f7_d2_failed_first_reconciliation_blocks_entries(tmp_path):
    harness = _toggle_harness(tmp_path)
    harness.transport.fail_position_reads = True

    with pytest.raises(ExchangeError):
        harness.backend.reconcile_positions()

    assert harness.backend.entries_blocked_reason == "exchange_state_unverified"
    assert harness.backend.posture() == (
        "ENTRIES BLOCKED (exchange_state_unverified)"
    )

    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "exchange_state_unverified"
    assert len(harness.transport.market_orders) == market_calls

    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.entries_blocked_reason == "exchange_state_unverified"

    # The gate is not permissive after a restart either.
    restarted = harness.new_backend()
    assert restarted.entries_blocked_reason == "exchange_state_unverified"
    assert restarted.place_order(_trade(position_size=1.0)) is None
    assert restarted.last_rejection == "exchange_state_unverified"


def test_f7_d2_failed_reconciliation_after_success_blocks_entries(tmp_path):
    harness = _toggle_harness(tmp_path)
    harness.backend.reconcile_positions()
    assert harness.backend.entries_blocked_reason is None
    assert harness.backend.place_order(_trade(position_size=1.0)) is not None

    harness.transport.fail_position_reads = True
    with pytest.raises(ExchangeError):
        harness.backend.reconcile_positions()

    assert harness.backend.entries_blocked_reason == "exchange_state_unverified"
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert harness.backend.last_rejection == "exchange_state_unverified"
    assert len(harness.transport.market_orders) == market_calls


def test_f7_d2_entries_resume_only_after_a_successful_reconciliation(tmp_path):
    harness = _toggle_harness(tmp_path)
    harness.transport.fail_position_reads = True
    with pytest.raises(ExchangeError):
        harness.backend.reconcile_positions()
    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "exchange_state_unverified"

    harness.transport.fail_position_reads = False
    harness.transport.positions = []
    harness.backend.reconcile_positions()

    assert harness.backend.entries_blocked_reason is None
    assert harness.backend.place_order(_trade(position_size=1.0)) is not None


def test_f7_d2_swallowed_analysis_reconcile_error_still_blocks_entries(tmp_path):
    from trader.exchange.service import TestnetTradingService

    harness = _toggle_harness(tmp_path)
    service = TestnetTradingService(harness.backend)
    harness.transport.fail_position_reads = True

    # The analysis path swallows the error; the entry gate must not.
    service.reconcile_for_analysis("BTC", 100.0)

    assert harness.backend.entries_blocked_reason == "exchange_state_unverified"
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=1.0)) is None
    assert harness.backend.last_rejection == "exchange_state_unverified"
    assert len(harness.transport.market_orders) == market_calls


def _conflicted_one_way_harness(tmp_path):
    """Return a harness whose ONE_WAY retry conflicts with a tracked LONG.

    A SHORT entry times out, a LONG entry is tracked, and the timed-out
    order's fill is then visible on the exchange. In one-way mode both sides
    share the ``BOTH`` position key, so retrying the SHORT entry would adopt
    a second record over the LONG position.

    Returns:
        The harness, the unresolved client order id and the tracked order.
    """
    harness = Harness(tmp_path)
    short_trade = _trade(side="SHORT", position_size=1.0)
    harness.transport.market_error = ExchangeTimeoutError("network failure")
    with pytest.raises(OrderOutcomeUnknownError):
        harness.backend.place_order(short_trade)
    pending_short = next(iter(harness.backend._pending_entries))

    tracked = harness.backend.place_order(_trade(side="LONG", position_size=2.0))
    assert tracked is not None
    assert len(harness.transport.protective_orders) == 2

    harness.transport.order_lookup[pending_short] = _filled_lookup(
        pending_short, side="SELL", position_side="BOTH", order_id=22224
    )
    return harness, pending_short, tracked


def test_f7_d1_one_way_opposite_side_fill_is_not_adopted(tmp_path):
    harness, pending_short, tracked = _conflicted_one_way_harness(tmp_path)
    market_calls = len(harness.transport.market_orders)

    conflicting = harness.backend.place_order(_trade(side="SHORT", position_size=1.0))

    assert conflicting is None
    assert harness.backend.last_rejection == "position_already_open"
    # No second record, no second protective pair, nothing cancelled.
    assert [o.order_id for o in harness.backend.get_open_positions()] == [
        tracked.order_id
    ]
    assert len(harness.transport.market_orders) == market_calls
    assert len(harness.transport.protective_orders) == 2
    assert harness.transport.cancels == []
    # The evidence stays unresolved and the shared position key stays blocked.
    assert harness.backend._submissions[pending_short] == "unknown"
    assert pending_short in harness.backend._pending_entries
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}


def test_f7_d1_repeated_adoption_retries_never_duplicate_records_or_protection(
    tmp_path,
):
    harness, pending_short, tracked = _conflicted_one_way_harness(tmp_path)
    short_trade = _trade(side="SHORT", position_size=1.0)
    market_calls = len(harness.transport.market_orders)

    for attempt in range(3):
        assert harness.backend.place_order(short_trade) is None
        # The first retry reaches adoption and refuses it. From then on the
        # placement gate refuses with the persisted symbol block, so a retry
        # can never reach adoption again.
        expected = (
            "position_already_open" if attempt == 0 else "duplicate_position_key"
        )
        assert harness.backend.last_rejection == expected
        assert harness.backend._submissions[pending_short] == "unknown"
        assert pending_short in harness.backend._pending_entries

    assert [o.order_id for o in harness.backend.get_open_positions()] == [
        tracked.order_id
    ]
    assert len(harness.transport.market_orders) == market_calls
    assert len(harness.transport.protective_orders) == 2
    assert harness.transport.cancels == []
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}
    assert stored.submissions[pending_short] == "unknown"


def test_f7_d1_recovery_stays_blocked_without_terminal_history_evidence(tmp_path):
    harness, pending_short, _tracked = _conflicted_one_way_harness(tmp_path)
    # A first refused retry establishes the adoption conflict.
    assert harness.backend.place_order(_trade(side="SHORT", position_size=1.0)) is None
    assert harness.backend.last_rejection == "position_already_open"

    filled = _filled_lookup(
        pending_short, side="SELL", position_side="BOTH", order_id=22224
    )
    # The tracked position is closed on the exchange, so the symbol is flat
    # and its remaining evidence is only the filled entry order. A filled
    # order is not terminal evidence: the cancellation is refused with -2011
    # and the history still reports FILLED.
    harness.transport.positions = []
    harness.transport.open_orders = []
    harness.transport.open_algo_orders = []
    harness.transport.all_orders = [filled]
    harness.transport.all_algo_orders = []

    harness.backend.reconcile_positions()

    assert any(
        call.get("origClientOrderId") == pending_short
        for call in harness.transport.cancels
    ), "the unresolved entry must be cancelled by its client order id"
    assert harness.backend._submissions[pending_short] == "unknown"
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    # A second pass changes nothing: the same evidence is still the only
    # evidence, and it is not terminal.
    harness.backend.reconcile_positions()
    assert harness.backend._submissions[pending_short] == "unknown"
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    assert harness.backend.entries_blocked_reason == "duplicate_position_key"
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert harness.backend.last_rejection == "duplicate_position_key"
    assert len(harness.transport.market_orders) == market_calls
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}
    assert stored.submissions[pending_short] == "unknown"


def test_f7_d1_unconfirmed_protection_does_not_hide_the_adoption_conflict(
    tmp_path,
):
    harness, pending_short, tracked = _conflicted_one_way_harness(tmp_path)
    assert harness.backend.place_order(_trade(side="SHORT", position_size=1.0)) is None
    assert harness.backend.last_rejection == "position_already_open"

    # The tracked LONG is still open but its legs are missing from the algo
    # listing, so this pass is unprotected. The protection condition must not
    # overwrite the adoption conflict that blocks the same symbol.
    harness.transport.positions = [_live_position(amount="2")]
    harness.transport.open_algo_orders = []
    report = harness.backend.reconcile_positions()

    assert report.unprotected == (tracked.order_id,)
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    assert harness.backend._submissions[pending_short] == "unknown"

    # Protection is restored, but the fill's ownership is still unresolved.
    record = harness.backend.protection_for(tracked)
    assert record is not None
    _resting_protection(harness, record)
    harness.backend.reconcile_positions()

    assert record.status is ProtectionStatus.PROTECTED
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    assert harness.backend._submissions[pending_short] == "unknown"
    assert harness.backend.entries_blocked_reason == "duplicate_position_key"
    assert harness.backend.posture() == (
        "ENTRIES BLOCKED for BTCUSDT:duplicate_position_key"
    )
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert harness.backend.last_rejection == "duplicate_position_key"
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}
    assert stored.submissions[pending_short] == "unknown"


def test_f7_d1_failed_protective_cancel_does_not_hide_the_adoption_conflict(
    tmp_path,
):
    harness, pending_short, tracked = _conflicted_one_way_harness(tmp_path)
    assert harness.backend.place_order(_trade(side="SHORT", position_size=1.0)) is None
    assert harness.backend.last_rejection == "position_already_open"
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }

    # The tracked position closes, but neither protective leg can be
    # cancelled, so the close leaves a recovery warning behind.
    harness.transport.cancel_error = ExchangeTransportError("cancel unavailable")
    closed = harness.backend.close_order(
        tracked, 104.0, PaperOrderStatus.CLOSED_BY_MARKET
    )

    record = harness.backend.protection_for(tracked)
    assert record is not None
    assert closed.status is PaperOrderStatus.CLOSED_BY_MARKET
    assert any(note.startswith("sl_cancel_failed") for note in record.notes)
    assert any(note.startswith("tp_cancel_failed") for note in record.notes)

    # The failed cancellation must not replace the adoption conflict.
    assert harness.backend.symbol_entry_blocks == {
        "BTCUSDT": "duplicate_position_key"
    }
    market_calls = len(harness.transport.market_orders)
    assert harness.backend.place_order(_trade(position_size=0.5)) is None
    assert harness.backend.last_rejection == "duplicate_position_key"
    assert len(harness.transport.market_orders) == market_calls
    assert harness.backend._submissions[pending_short] == "unknown"
    stored = ExchangeStateStore(harness.state_path).load()
    assert stored.symbol_blocks == {"BTCUSDT": "duplicate_position_key"}


@pytest.mark.parametrize(
    "reason",
    ["quantity_mismatch", "untracked_position", "duplicate_position_key"],
)
def test_f7_d1_recovery_warning_never_replaces_a_position_block(tmp_path, reason):
    harness = Harness(tmp_path)
    backend = harness.backend
    backend._block_symbol("BTCUSDT", reason)

    for warning in (
        "protective_order_unresolved",
        "protection_unconfirmed",
        "entry_order_unresolved",
    ):
        backend._block_symbol("BTCUSDT", warning)
        assert backend.symbol_entry_blocks == {"BTCUSDT": reason}

    # A position reason still replaces a plain recovery warning.
    backend._block_symbol("ETHUSDT", "protective_order_unresolved")
    backend._block_symbol("ETHUSDT", "duplicate_position_key")
    assert backend.symbol_entry_blocks == {
        "BTCUSDT": reason,
        "ETHUSDT": "duplicate_position_key",
    }
