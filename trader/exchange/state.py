"""Persisted exchange state for the Binance Futures testnet backend.

Duplicate prevention and restart reconciliation both depend on knowing what
was already submitted. That knowledge therefore has to survive a process
restart, and it must live somewhere other than the paper account file: the
paper account is a simulation, and a testnet order record must never be
mistaken for a simulated position.

The store is deliberately fail-closed:

- A missing file means "this account has no exchange history yet", which is
  safe for a first run.
- A file that exists but is empty, cannot be parsed, lacks a version, or
  contains an invalid record, raises :class:`ExchangeStateError`. It is never
  replaced with an empty record, because doing so would forget an outstanding
  order and allow a duplicate submission.

Writes are atomic: a temporary file in the same directory is flushed and
fsynced, then moved into place, and the directory is fsynced so the rename
itself is durable. A failed write leaves the previous file untouched.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from trader.exchange.errors import ExchangeStateError
from trader.exchange.protection import ProtectiveOrders
from trader.paper.order import PaperOrder
from trader.paper.storage import _dict_to_order, _order_to_dict, _sync_directory

#: Default location of the testnet execution state. It is intentionally a
#: different file from ``logs/paper_state.json`` so the two modes can never
#: read or overwrite each other's records.
DEFAULT_EXCHANGE_STATE_PATH = Path("logs/exchange_state.json")

#: Bumped when the persisted shape changes in an incompatible way.
STATE_VERSION = 1


@dataclass
class ExchangeStateSnapshot:
    """One complete, restorable view of the backend's exchange state.

    Attributes:
        submissions: Client order id -> submission-ledger state.
        pending_close: Local order id -> unanswered close client order id.
        pending_entries: Client order id -> the entry details needed to
            adopt a fill discovered after a restart.
        open_orders: Positions still open on the exchange.
        closed_orders: Positions this backend already closed.
        protection: Local order id -> protective-order record.
        entries_blocked_reason: A reason new entries must stay blocked, or
            None. Reconciliation may clear this after positive evidence.
        entries_locked_reason: An operator emergency stop. While set, no new
            entry may be submitted, and reconciliation never clears it.
        submission_symbols: Client order id -> exchange symbol, so an
            unresolved submission can be attributed to one symbol.
        symbol_blocks: Exchange symbol -> reason entries for it stay blocked.
    """

    submissions: dict[str, str] = field(default_factory=dict)
    pending_close: dict[str, str] = field(default_factory=dict)
    pending_entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    open_orders: list[PaperOrder] = field(default_factory=list)
    closed_orders: list[PaperOrder] = field(default_factory=list)
    protection: dict[str, ProtectiveOrders] = field(default_factory=dict)
    entries_blocked_reason: str | None = None
    entries_locked_reason: str | None = None
    submission_symbols: dict[str, str] = field(default_factory=dict)
    symbol_blocks: dict[str, str] = field(default_factory=dict)


def _atomic_write_text(path: Path, payload: str) -> None:
    """Atomically replace ``path`` with ``payload``.

    Raises:
        OSError: When the write, flush, fsync, replace or directory fsync
            fails. The existing file is left untouched when the replace
            has not happened.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = -1
    temp_path: str | None = None
    try:
        descriptor, temp_path = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
        _sync_directory(path.parent)
    finally:
        if descriptor != -1:
            os.close(descriptor)
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


class ExchangeStateStore:
    """Reads and writes one exchange-state JSON file.

    Args:
        path: File to read and write. Defaults to
            :data:`DEFAULT_EXCHANGE_STATE_PATH`.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else DEFAULT_EXCHANGE_STATE_PATH

    @property
    def path(self) -> Path:
        """The file this store reads and writes."""
        return self._path

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def load(self) -> ExchangeStateSnapshot:
        """Read the persisted state.

        A missing file yields an empty snapshot (first run). An existing
        file that is empty, malformed, missing a version, or otherwise
        invalid raises, so a corrupt record can never be silently mistaken
        for "nothing was ever submitted".

        Raises:
            ExchangeStateError: When the file is unreadable, empty,
                malformed, missing a version, of an unsupported version, or
                contains an invalid record.
        """
        if not self._path.exists():
            return ExchangeStateSnapshot()

        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} could not be read."
            ) from exc

        if not raw.strip():
            raise ExchangeStateError(
                f"The exchange state file {self._path} is empty."
            )

        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} is not valid JSON."
            ) from exc

        if not isinstance(data, Mapping):
            raise ExchangeStateError(
                f"The exchange state file {self._path} is not a JSON object."
            )

        if "version" not in data:
            raise ExchangeStateError(
                f"The exchange state file {self._path} has no version; "
                f"expected {STATE_VERSION}."
            )
        version = data["version"]
        if type(version) is not int or version != STATE_VERSION:
            raise ExchangeStateError(
                f"The exchange state file {self._path} has unsupported "
                f"version {version!r}; expected {STATE_VERSION}."
            )

        try:
            return ExchangeStateSnapshot(
                submissions=_string_map(data.get("submissions")),
                pending_close=_string_map(data.get("pending_close")),
                pending_entries=_record_map(data.get("pending_entries")),
                open_orders=_order_list(data.get("open_orders")),
                closed_orders=_order_list(data.get("closed_orders")),
                protection=_protection_map(data.get("protection")),
                entries_blocked_reason=_optional_str(
                    data.get("entries_blocked_reason")
                ),
                entries_locked_reason=_optional_str(
                    data.get("entries_locked_reason")
                ),
                submission_symbols=_string_map(
                    data.get("submission_symbols")
                ),
                symbol_blocks=_string_map(data.get("symbol_blocks")),
            )
        except ValueError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} is invalid: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def save(self, snapshot: ExchangeStateSnapshot) -> None:
        """Persist ``snapshot`` atomically.

        Raises:
            ExchangeStateError: When the payload cannot be serialized, the
                file cannot be replaced, or its rename cannot be made
                durable. The previous file is preserved when replacement
                has not happened.
        """
        payload = {
            "version": STATE_VERSION,
            "submissions": dict(snapshot.submissions),
            "pending_close": dict(snapshot.pending_close),
            "pending_entries": dict(snapshot.pending_entries),
            "open_orders": [_order_to_dict(order) for order in snapshot.open_orders],
            "closed_orders": [
                _order_to_dict(order) for order in snapshot.closed_orders
            ],
            "protection": {
                order_id: record.to_record()
                for order_id, record in snapshot.protection.items()
            },
            "entries_blocked_reason": snapshot.entries_blocked_reason,
            "entries_locked_reason": snapshot.entries_locked_reason,
            "submission_symbols": dict(snapshot.submission_symbols),
            "symbol_blocks": dict(snapshot.symbol_blocks),
        }
        try:
            text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ExchangeStateError(
                "The exchange state could not be serialized."
            ) from exc

        try:
            _atomic_write_text(self._path, text)
        except OSError as exc:
            raise ExchangeStateError(
                f"The exchange state file {self._path} could not be written."
            ) from exc


# ---------------------------------------------------------------------------
# Record validation helpers
# ---------------------------------------------------------------------------


def _optional_str(value: Any) -> str | None:
    """Return a non-empty string, or None for an absent value."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty string or null")
    return value


def _string_map(value: Any) -> dict[str, str]:
    """Validate a mapping of non-empty string keys to string values."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a JSON object")
    result: dict[str, str] = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(item, str)
            or not item.strip()
        ):
            raise ValueError(
                "expected non-empty string keys and values"
            )
        result[key] = item
    return result


def _record_map(value: Any) -> dict[str, dict[str, Any]]:
    """Validate a mapping of string keys to JSON objects."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a JSON object")
    result: dict[str, dict[str, Any]] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, Mapping):
            raise ValueError("expected an object of objects")
        result[key] = dict(item)
    return result


def _order_list(value: Any) -> list[PaperOrder]:
    """Validate and rebuild a list of saved orders."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("expected a list of orders")
    orders: list[PaperOrder] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ValueError("expected order objects")
        try:
            orders.append(_dict_to_order(dict(entry)))
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
    return orders


def _protection_map(value: Any) -> dict[str, ProtectiveOrders]:
    """Validate and rebuild the protective-order records."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("expected a protective-order object")
    result: dict[str, ProtectiveOrders] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("expected string order ids")
        result[key] = ProtectiveOrders.from_record(item)
    return result
