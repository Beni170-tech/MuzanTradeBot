"""Exchange errors for the Binance Futures testnet integration.

No error message in this module ever contains an API key, an API secret, a
signature, or a full signed request URL. Callers may safely surface these
messages in logs or Telegram replies.
"""

from __future__ import annotations


class ExchangeError(Exception):
    """Base class for every exchange-layer failure."""


class ExchangeConfigurationError(ExchangeError, ValueError):
    """The exchange configuration cannot be used safely."""


class LiveExecutionForbiddenError(ExchangeError, RuntimeError):
    """A live (real-money) endpoint or mode was requested.

    Real-money LIVE execution is not implemented and must stay unavailable.
    """


class ExchangeTransportError(ExchangeError):
    """The request did not complete at the network level."""


class ExchangeTimeoutError(ExchangeTransportError):
    """The request timed out or the connection failed while sending it."""


class ExchangeAPIError(ExchangeError):
    """Binance answered with an error code.

    Attributes:
        status: HTTP status code, when one was received.
        code: Binance error code (negative integer), when one was received.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


class ExchangeAuthError(ExchangeAPIError):
    """Authentication failed: bad key, bad signature or bad timestamp."""


class ExchangeRateLimitError(ExchangeAPIError):
    """Binance rate-limited or banned the request."""


class OrderRejectedError(ExchangeAPIError):
    """Binance explicitly rejected an order."""


class OrderNotFoundError(ExchangeAPIError):
    """The queried order does not exist on the exchange."""


class OrderOutcomeUnknownError(ExchangeError):
    """The submission outcome is unknown and must be reconciled first.

    Raised when the request timed out, the connection failed, or Binance
    reported that it could not confirm the result. The order is **never**
    retried automatically: the caller must reconcile the order status by
    ``client_order_id`` before any further submission.

    Attributes:
        client_order_id: The idempotency id sent with the submission.
    """

    def __init__(self, message: str, *, client_order_id: str) -> None:
        super().__init__(message)
        self.client_order_id = client_order_id


class PrecisionError(ExchangeError, ValueError):
    """A quantity or price does not satisfy the exchange symbol filters."""


class ProtectionUnconfirmedError(ExchangeError):
    """A position is open on the exchange without confirmed protection.

    Raised when exchange-side stop-loss/take-profit orders could not be
    confirmed. The position is real, so this is never reported as a plain
    rejection: the caller must tell the operator that the exposure exists
    and is unprotected. New entries stay blocked until reconciliation can
    confirm protection again.

    Attributes:
        order_id: The local order id of the unprotected position.
    """

    def __init__(self, message: str, *, order_id: str) -> None:
        super().__init__(message)
        self.order_id = order_id


class EmergencyStopChangedError(ExchangeError):
    """A newer emergency stop was engaged while an operator resumed.

    The stop a /resume verification set out to release is not the stop now
    in force, so clearing it would silently cancel the newer engagement.
    The lock therefore stays in place and the operator has to resume again.
    """


class ExchangeStateError(ExchangeError, RuntimeError):
    """The persisted exchange state is unreadable or cannot be written.

    Exchange state is what makes duplicate prevention and restart
    reconciliation possible, so a broken state file must block trading
    instead of being replaced with an empty one.
    """
