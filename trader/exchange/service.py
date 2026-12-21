"""Telegram-facing adapter for Binance Futures testnet execution.

The Telegram analysis and close flows were written against
:class:`~trader.paper.service.PaperTradingService`. Rather than duplicate
those flows, this adapter exposes exactly the surface they use and routes
every operation to the testnet execution backend:

============================  ============================================
Service call                  Testnet behaviour
============================  ============================================
``place_trade``               ``backend.place_order`` (exchange order)
``close_position_by_id``      ``backend.close_order`` (reduce-only)
``open_positions``            tracked exchange positions
``closed_positions``          locally recorded exchange closes
``summary``                   ``ExecutionBackend`` contract values
``save_account``              no-op: the backend persists its own state
``execution_backend``         the testnet backend itself
============================  ============================================

``save_account`` is deliberately a no-op. In TESTNET mode nothing may be
written to ``logs/paper_state.json``: a simulated position and a real
testnet position must never share a file. Durable exchange state lives in
``logs/exchange_state.json`` through
:class:`~trader.exchange.state.ExchangeStateStore`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from trader.exchange.backend import MODE_TESTNET, BinanceFuturesTestnetBackend
from trader.exchange.errors import ExchangeError, OrderOutcomeUnknownError
from trader.execution.contract import ExecutionBackend
from trader.paper.order import PaperOrder, PaperOrderStatus
from trader.paper.rules import is_valid_exit_price
from trader.paper.summary import PaperAccountSummary

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trader.trade import Trade

logger = logging.getLogger(__name__)

#: Execution-mode label shown in Telegram messages.
TESTNET_MODE_LABEL = "TESTNET"


class TestnetTradingService:
    """Adapter that exposes the paper service surface over testnet execution.

    Args:
        backend: The testnet execution backend to route every call to.
    """

    #: Used by the handler layer to label messages and pick behaviour.
    execution_mode = MODE_TESTNET

    #: TESTNET positions are protected by exchange-side stop and target
    #: orders, so the bot must never trail a local stop here. Moving it
    #: would change only the bot's own record while the exchange kept the
    #: original protective order, and the position would then be reported
    #: as protected by a stop the exchange does not hold.
    supports_local_trailing_stop = False

    def __init__(self, backend: BinanceFuturesTestnetBackend) -> None:
        self._backend = backend

    @property
    def backend(self) -> BinanceFuturesTestnetBackend:
        """The testnet backend this service routes to."""
        return self._backend

    # ------------------------------------------------------------------
    # Execution backend access
    # ------------------------------------------------------------------

    def execution_backend(self) -> ExecutionBackend:
        """Return the testnet backend behind this service."""
        return self._backend

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_account(self, path: str | Path | None = None) -> None:
        """Do nothing: exchange state is persisted by the backend.

        The argument exists only because the shared Telegram close path
        passes the paper state path. Accepting and ignoring it guarantees a
        testnet close can never write into the paper account file.
        """
        # Intentionally empty; see the module docstring.
        return None

    # ------------------------------------------------------------------
    # Emergency control
    # ------------------------------------------------------------------

    @property
    def entries_locked_reason(self) -> str | None:
        """The operator emergency lock's reason, or None when it is off."""
        return self._backend.entries_locked_reason

    def emergency_stop(self, reason: str = "operator_emergency_stop") -> None:
        """Block every new entry until an operator explicitly resumes.

        Raises:
            ExchangeStateError: When the lock cannot be persisted.
        """
        self._backend.emergency_stop(reason)

    def clear_emergency_stop(self, expected_epoch: int | None = None) -> None:
        """Release the operator emergency lock.

        Args:
            expected_epoch: The lock epoch captured before verification; the
                lock is only released when it is still current.

        Raises:
            EmergencyStopChangedError: When a newer stop was engaged since
                the epoch was captured.
            ExchangeStateError: When the lock cannot be persisted; the lock
                stays in force.
        """
        self._backend.clear_emergency_stop(expected_epoch)

    # ------------------------------------------------------------------
    # Trading operations
    # ------------------------------------------------------------------

    def place_trade(self, trade: Trade) -> PaperOrder | None:
        """Place an approved trade on the testnet exchange.

        Returns:
            The tracked position on a confirmed fill, or None when the
            backend refused (duplicate, Guardian block, unfilled order,
            untradeable size). The reason is on ``backend.last_rejection``.

        Raises:
            OrderOutcomeUnknownError: When the exchange cannot confirm the
                submission. The handler reports this honestly.
            ExchangeError: When the exchange is unavailable.
        """
        return self._backend.place_order(trade)

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder | None:
        """Close the first open testnet position for a symbol."""
        if not is_valid_exit_price(exit_price):
            return None
        positions = self._backend.get_open_positions_by_symbol(symbol)
        if not positions:
            return None
        return self._backend.close_order(positions[0], exit_price, status, exit_at)

    def close_position_by_id(
        self,
        order_id: str,
        exit_price: float,
        status: PaperOrderStatus,
        exit_at: str | None = None,
    ) -> PaperOrder | None:
        """Close exactly one testnet position, selected by order id."""
        if not is_valid_exit_price(exit_price):
            return None
        target = self.get_position_by_id(order_id)
        if target is None:
            return None
        return self._backend.close_order(target, exit_price, status, exit_at)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def summary(self) -> PaperAccountSummary:
        """Build the account summary from one backend snapshot."""
        snapshot = self._backend.summary_snapshot()
        return PaperAccountSummary(
            initial_balance=snapshot.initial_balance,
            current_balance=snapshot.current_balance,
            open_positions=list(snapshot.open_positions),
            closed_count=snapshot.closed_count,
            total_realized_pnl=snapshot.total_realized_pnl,
            open_pnl=snapshot.open_pnl,
            equity=snapshot.equity,
        )

    def open_positions(self) -> list[PaperOrder]:
        """Return the tracked open testnet positions."""
        return list(self._backend.get_open_positions())

    def closed_positions(self) -> list[PaperOrder]:
        """Return the locally recorded closed testnet positions."""
        return list(self._backend.get_closed_positions())

    def get_position(self, symbol: str) -> PaperOrder | None:
        """Return the first open testnet position for a symbol."""
        positions = self._backend.get_open_positions_by_symbol(symbol)
        if not positions:
            return None
        return positions[0]

    def get_position_by_id(self, order_id: str) -> PaperOrder | None:
        """Return the open testnet position with the exact order id."""
        target = (order_id or "").strip().upper()
        if not target:
            return None
        for order in self._backend.get_open_positions():
            if str(order.order_id).strip().upper() == target:
                return order
        return None

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile(self):
        """Reconcile local records with the exchange.

        Returns:
            The backend's reconciliation report.

        Raises:
            ExchangeError: When the exchange cannot be reached.
        """
        return self._backend.reconcile_positions()

    def reconcile_for_analysis(self, symbol: str, current_price: float) -> None:
        """Reconcile before a new analysis entry.

        Testnet positions are protected by exchange-side stop and target
        orders, so the bot never closes them itself on a price breach: the
        exchange does. Reconciling here keeps the local records honest
        without risking a second close.

        Args:
            symbol: The symbol being analysed.
            current_price: The fresh quote (recorded as the mark when the
                position tracks that symbol).
        """
        try:
            report = self._backend.reconcile_positions()
        except ExchangeError as exc:
            logger.warning(
                "Testnet reconciliation before analysis failed: %s", exc
            )
            return
        # The mark is recorded by the backend under its thread lock, so it
        # can never race a close or a reconciliation of the same position.
        self._backend.record_mark(symbol, current_price)
        if report.unprotected:
            logger.warning(
                "Testnet positions without confirmed protection: %s",
                ", ".join(report.unprotected),
            )
