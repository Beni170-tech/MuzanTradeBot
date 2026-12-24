"""Exchange-side protective order bookkeeping.

A position is only reported as protected when **both** the stop-loss and the
take-profit order were accepted by the exchange and are still resting. The
status is deliberately three-valued: "not yet confirmed" is never presented
as protected, and an unconfirmed position blocks further unprotected entries.

This module is pure: it holds no client, performs no I/O and never places,
cancels or reconciles an order by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping

#: Resting statuses that count as an accepted protective order.
RESTING_STATUSES = frozenset({"NEW", "PARTIALLY_FILLED"})

#: Statuses that mean the protective order is gone for good.
#:
#: ``TRIGGERED`` and ``FINISHED`` are Algo Service statuses. A triggered
#: conditional order has already become a regular order, so it can never fire
#: again; a finished one is complete. Neither can still cover the position.
INACTIVE_STATUSES = frozenset(
    {
        "CANCELED",
        "EXPIRED",
        "EXPIRED_IN_MATCH",
        "REJECTED",
        "TRIGGERED",
        "FINISHED",
    }
)


class ProtectionStatus(str, Enum):
    """How well confirmed a position's exchange-side protection is."""

    #: Protective orders were submitted but not yet confirmed resting.
    PENDING = "PENDING"
    #: Both protective orders are accepted and resting on the exchange.
    PROTECTED = "PROTECTED"
    #: Protection is missing, rejected or otherwise unconfirmed.
    UNCONFIRMED = "UNCONFIRMED"


@dataclass
class ProtectiveOrders:
    """The protective orders that belong to one open position.

    Attributes:
        stop_client_order_id: Client id of the stop-loss order.
        stop_order_id: Exchange id of the stop-loss order, once known.
        take_profit_client_order_id: Client id of the take-profit order.
        take_profit_order_id: Exchange id of the take-profit order.
        status: Confirmation state of the pair.
        stop_price: Trigger price sent for the stop-loss.
        take_profit_price: Trigger price sent for the take-profit.
        notes: Human-readable diagnostics (never credentials).
    """

    stop_client_order_id: str | None = None
    stop_order_id: int | None = None
    take_profit_client_order_id: str | None = None
    take_profit_order_id: int | None = None
    status: ProtectionStatus = ProtectionStatus.PENDING
    stop_price: float | None = None
    take_profit_price: float | None = None
    notes: list[str] = field(default_factory=list)

    def is_confirmed(self) -> bool:
        """Return True only when both orders are accepted and resting."""
        return (
            self.status is ProtectionStatus.PROTECTED
            and self.stop_order_id is not None
            and self.take_profit_order_id is not None
        )

    def is_confirmed_by(self, open_orders: Mapping[int, str]) -> bool:
        """Return True when both orders are resting right now.

        Args:
            open_orders: Exchange order id -> exchange status, for every
                currently open order.

        Returns:
            True only when both protective order ids are present and
            resting. A protective order that disappeared means the
            position is no longer protected by it.
        """
        if self.stop_order_id is None or self.take_profit_order_id is None:
            return False
        return (
            open_orders.get(self.stop_order_id) in RESTING_STATUSES
            and open_orders.get(self.take_profit_order_id) in RESTING_STATUSES
        )

    def mark_protected(self) -> None:
        """Record that both protective orders are confirmed resting."""
        self.status = ProtectionStatus.PROTECTED

    def mark_unconfirmed(self, reason: str) -> None:
        """Record that protection could not be confirmed."""
        self.status = ProtectionStatus.UNCONFIRMED
        if reason and reason not in self.notes:
            self.notes.append(reason)

    def order_ids(self) -> tuple[int, ...]:
        """Return the known exchange order ids for this pair."""
        return tuple(
            order_id
            for order_id in (self.stop_order_id, self.take_profit_order_id)
            if order_id is not None
        )

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-serializable record for persistence."""
        return {
            "stop_client_order_id": self.stop_client_order_id,
            "stop_order_id": self.stop_order_id,
            "take_profit_client_order_id": self.take_profit_client_order_id,
            "take_profit_order_id": self.take_profit_order_id,
            "status": self.status.value,
            "stop_price": self.stop_price,
            "take_profit_price": self.take_profit_price,
            "notes": list(self.notes),
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> ProtectiveOrders:
        """Rebuild a record written by :meth:`to_record`.

        Raises:
            ValueError: When the record is not a mapping or its status is
                not a known :class:`ProtectionStatus`.
        """
        if not isinstance(data, Mapping):
            raise ValueError("Protective-order record must be an object.")
        raw_status = str(data.get("status") or "").strip().upper()
        try:
            status = ProtectionStatus(raw_status)
        except ValueError:
            raise ValueError(
                f"Unknown protection status {raw_status!r}."
            ) from None
        notes = data.get("notes")
        if notes is None:
            notes = []
        if not isinstance(notes, list) or not all(
            isinstance(note, str) for note in notes
        ):
            raise ValueError(
                "Protective-order notes must be a list of strings."
            )
        return cls(
            stop_client_order_id=_optional_str(data.get("stop_client_order_id")),
            stop_order_id=_optional_int(data.get("stop_order_id")),
            take_profit_client_order_id=_optional_str(
                data.get("take_profit_client_order_id")
            ),
            take_profit_order_id=_optional_int(data.get("take_profit_order_id")),
            status=status,
            stop_price=_optional_float(data.get("stop_price")),
            take_profit_price=_optional_float(data.get("take_profit_price")),
            notes=list(notes),
        )


def _optional_str(value: Any) -> str | None:
    """Return a non-empty string, or None when the field is absent."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty string or null")
    return value


def _optional_int(value: Any) -> int | None:
    """Return a positive integer, or None when the field is absent."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("expected a positive integer or null")
    return value


def _optional_float(value: Any) -> float | None:
    """Return a finite number, or None when the field is absent."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("expected a finite number or null")
    return float(value)


def protection_label(order: Any) -> str:
    """Return the protection label recorded on an order's notes.

    Args:
        order: A PaperOrder-like object carrying ``notes``.

    Returns:
        ``"PROTECTED"``, ``"UNCONFIRMED"``, ``"PENDING"`` or ``"UNKNOWN"``
        when no label was recorded.
    """
    notes = getattr(order, "notes", None) or []
    for note in notes:
        if not isinstance(note, str):
            continue
        for status in ProtectionStatus:
            if note == f"protection={status.value}":
                return status.value
    return "UNKNOWN"
