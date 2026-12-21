"""Background monitor for TESTNET positions (Task F8).

The exchange owns the exits on TESTNET: the ``STOP_MARKET`` and
``TAKE_PROFIT_MARKET`` orders placed with the entry fire while the bot is
idle. Without a periodic look at the exchange, the bot's own records,
``/positions``, ``/stats`` and the risk gates would keep showing a
position the exchange already closed.

This monitor only calls the existing reconciliation
(:meth:`TestnetTradingService.reconcile`). It never places, closes or
cancels an order, and it never writes a block itself: reconciliation
already releases a symbol only on positive exchange evidence and blocks
entries when the exchange cannot be read.

The loop runs as an asyncio task on the Telegram event loop, so it never
blocks polling. A failed cycle is logged and the loop continues; the
account-level block set by the failed reconciliation keeps new entries
closed until a later cycle succeeds.

The monitor also pushes Telegram alerts through the existing
:class:`~alerts.manager.AlertManager` (Task F9) for the findings that
need a human: a position the exchange closed, an unprotected position,
a quantity mismatch, an untracked position, and entries blocked by a
failed exchange check. Alerts are informational only -- they never open,
close, cancel or change a trade. Each finding alerts once and is
forgotten when reconciliation stops reporting it, so a 45 second cycle
does not repeat the same alert.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Callable

from trader.exchange.errors import ExchangeError

if TYPE_CHECKING:
    from alerts.manager import AlertManager
    from trader.exchange.backend import ReconciliationReport
    from trader.exchange.service import TestnetTradingService

logger = logging.getLogger(__name__)

#: One reconciliation call, returning a report. Injectable for tests.
_ReconcileFn = Callable[[], "ReconciliationReport"]

#: Block reason the backend sets when a read fails, and the alert key for it.
_EXCHANGE_UNVERIFIED = "exchange_state_unverified"
_BLOCKED_ALERT_KEY = f"blocked:{_EXCHANGE_UNVERIFIED}"


class TestnetPositionMonitor:
    """Periodically reconcile TESTNET records with the exchange.

    The monitor has exactly one job: call reconciliation on an interval.
    It has no order-submitting dependency, so it cannot open a trade even
    by mistake.
    """

    def __init__(
        self,
        service: "TestnetTradingService",
        interval_seconds: float = 45.0,
        *,
        reconcile_fn: _ReconcileFn | None = None,
        alert_manager: "AlertManager | None" = None,
    ) -> None:
        """Initialize the monitor.

        Args:
            service: The testnet service whose reconciliation is reused.
            interval_seconds: Seconds between reconciliation cycles. Must
                be positive.
            reconcile_fn: Optional override for the reconciliation call.
                Defaults to ``service.reconcile``.
            alert_manager: Optional AlertManager used to push the alerts
                for findings that need a human. It is only ever awaited,
                never given an order: alerts cannot change a trade.

        Raises:
            ValueError: When ``interval_seconds`` is not positive.
        """
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")

        self._service = service
        self._interval = float(interval_seconds)
        self._reconcile = reconcile_fn or service.reconcile
        self._alerts = alert_manager

        # Alert keys already sent. A key stays here while reconciliation
        # keeps reporting the same finding and is dropped as soon as it
        # clears, so a resolved issue alerts again if it comes back.
        self._alerted: set[str] = set()

        self._task: asyncio.Task[None] | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the monitoring loop as an asyncio task.

        Safe to call twice: a duplicate start keeps the existing task.
        PTB calls this from its async ``post_init`` hook, so the task is
        created on the polling loop.
        """
        if self._running:
            logger.info(
                "Testnet position monitor already running; skipping "
                "duplicate start."
            )
            return

        self._running = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop running (synchronous caller or test): create one, as
            # the paper monitor does. It is not run automatically.
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        self._task = loop.create_task(
            self._run_loop(), name="TestnetPositionMonitor"
        )
        logger.info(
            "Testnet position monitor started (interval=%.1fs).",
            self._interval,
        )

    async def aclose(self) -> None:
        """Cancel and await the monitoring task on the running loop."""
        task = self._task

        if task is None:
            self._running = False
            return

        if task.done():
            self._task = None
            self._running = False
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "Testnet position monitor aclose() requires a running "
                "event loop; the task was not cancelled or awaited and its "
                "reference is preserved."
            )
            return

        if task.get_loop() is not running_loop:
            logger.warning(
                "Testnet position monitor task belongs to a different "
                "event loop; the task was not cancelled or awaited and its "
                "reference is preserved."
            )
            return

        self._task = None
        self._running = False
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        logger.info("Testnet position monitor stopped.")

    def stop(self) -> None:
        """Request shutdown from synchronous code; never raises."""
        if self._task is None and not self._running:
            return

        self._running = False
        task = self._task
        self._task = None

        if task is None or task.done():
            return

        loop = task.get_loop()
        if loop.is_closed():
            logger.warning(
                "Testnet position monitor task cannot be cancelled because "
                "its event loop is already closed."
            )
            return

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            logger.info(
                "Testnet position monitor stop() called from a running "
                "event loop; cancellation requested but not awaited."
            )
            task.cancel()
            return

        task.cancel()
        try:
            loop.run_until_complete(task)
        except (RuntimeError, asyncio.CancelledError):
            pass
        except Exception:
            logger.exception("Testnet monitor task error during stop.")

        logger.info("Testnet position monitor stopped.")

    @property
    def is_running(self) -> bool:
        """Return True when the monitoring loop is running."""
        return self._running

    # ------------------------------------------------------------------
    # Loop and cycle
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        """Reconcile immediately, then once per interval until stopped."""
        logger.info("Testnet position monitor loop entered.")
        while self._running:
            try:
                await self.run_cycle()
            except asyncio.CancelledError:
                logger.info("Testnet position monitor loop cancelled.")
                break
            except Exception:
                # run_cycle already swallows exchange failures; this guards
                # against anything unexpected so the loop keeps running.
                logger.exception(
                    "Testnet position monitor cycle failed; continuing."
                )
            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                logger.info(
                    "Testnet position monitor loop cancelled during sleep."
                )
                break
        logger.info("Testnet position monitor loop exited.")

    async def run_cycle(self) -> "ReconciliationReport | None":
        """Run one reconciliation cycle.

        Reconciliation is synchronous and performs HTTP requests, so it
        runs in a worker thread and never blocks Telegram polling.

        A failure never stops the monitor and never unblocks a symbol:
        the backend has already set the account block and persisted it
        when a read failed, and the next cycle tries again.

        Returns:
            The reconciliation report, or None when the exchange could not
            be read.
        """
        try:
            report = await asyncio.to_thread(self._reconcile)
        except ExchangeError as exc:
            logger.warning(
                "Testnet reconciliation failed; new entries stay blocked "
                "until the exchange can be verified: %s",
                exc,
            )
            await self._alert_blocked()
            return None
        except Exception:
            logger.exception(
                "Testnet reconciliation raised unexpectedly; new entries "
                "stay blocked until the exchange can be verified."
            )
            await self._alert_blocked()
            return None

        self._log_report(report)
        await self._alert_report(report)
        return report

    def _log_report(self, report: "ReconciliationReport") -> None:
        """Log what the reconciliation found; never act on it."""
        for order_id in getattr(report, "closed_locally", ()):
            logger.info(
                "Exchange had no position for %s; closed locally at the "
                "last recorded mark.",
                order_id,
            )
        for order_id in getattr(report, "adopted", ()):
            logger.info("Startup reconciliation adopted position %s.", order_id)
        for order_id in getattr(report, "unprotected", ()):
            logger.warning(
                "Testnet position %s has no confirmed exchange-side "
                "protection; its symbol stays blocked for new entries.",
                order_id,
            )
        for order_id in getattr(report, "quantity_mismatches", ()):
            logger.warning(
                "Testnet position %s disagrees with the exchange quantity; "
                "its symbol stays blocked for new entries.",
                order_id,
            )
        for symbol in getattr(report, "untracked_symbols", ()):
            logger.warning(
                "The exchange holds an untracked position on %s; it is "
                "never adopted automatically.",
                symbol,
            )

    # ------------------------------------------------------------------
    # Alerts (informational only; never change a trade)
    # ------------------------------------------------------------------

    async def _alert_report(self, report: "ReconciliationReport") -> None:
        """Alert once for each finding in a reconciliation report."""
        events: list[tuple[str, str, tuple[str, ...]]] = []
        for order_id in getattr(report, "closed_locally", ()):
            events.append(
                (
                    f"closed:{order_id}",
                    "testnet_position_closed",
                    (order_id,),
                )
            )
        for order_id in getattr(report, "unprotected", ()):
            events.append(
                (
                    f"unprotected:{order_id}",
                    "testnet_unprotected_position",
                    (order_id,),
                )
            )
        for order_id in getattr(report, "quantity_mismatches", ()):
            events.append(
                (
                    f"quantity:{order_id}",
                    "testnet_quantity_mismatch",
                    (order_id,),
                )
            )
        for symbol in getattr(report, "untracked_symbols", ()):
            events.append(
                (
                    f"untracked:{symbol}",
                    "testnet_untracked_position",
                    (symbol,),
                )
            )
        await self._send_new(events)

    async def _alert_blocked(self) -> None:
        """Alert once per outage that entries are blocked unverified."""
        if _BLOCKED_ALERT_KEY in self._alerted:
            return
        self._alerted.add(_BLOCKED_ALERT_KEY)
        await self._emit("testnet_entries_blocked", _EXCHANGE_UNVERIFIED)

    async def _send_new(
        self, events: list[tuple[str, str, tuple[str, ...]]]
    ) -> None:
        """Send only the findings that were not already reported.

        A successful reconciliation is the evidence that an issue
        cleared, so every key absent from this cycle is forgotten here.
        That is what allows a re-occurring problem to alert again without
        repeating itself every cycle while it lasts.
        """
        keys = {key for key, _, _ in events}
        self._alerted &= keys

        for key, method, args in events:
            if key in self._alerted:
                continue
            self._alerted.add(key)
            await self._emit(method, *args)

    async def _emit(self, method: str, *args) -> None:
        """Await one alert through the shared AlertManager; never raise."""
        alerts = self._alerts
        if alerts is None:
            return
        try:
            await getattr(alerts, method)(*args)
        except Exception:
            logger.exception(
                "Testnet monitor alert %s failed; alert dropped.", method
            )
