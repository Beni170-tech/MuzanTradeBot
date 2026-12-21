"""HTTP transport for the Binance Futures testnet client.

The client depends on the small :class:`HttpTransport` protocol rather than
on ``urllib`` directly, so tests can drive deterministic responses without
network access. The default implementation uses only the standard library,
so the exchange layer adds no dependency to ``requirements.txt``.
"""

from __future__ import annotations

import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

from trader.exchange.auth import encode_params
from trader.exchange.errors import ExchangeTimeoutError, ExchangeTransportError

#: Deliberately contains no URL, query string, signature or credential.
NETWORK_FAILURE_MESSAGE = (
    "network failure while contacting the Binance Futures testnet"
)


@dataclass(frozen=True)
class HttpResponse:
    """A raw HTTP response.

    Attributes:
        status: HTTP status code.
        body: Response body decoded as UTF-8 (replacement on bad bytes).
        headers: Response headers.
    """

    status: int
    body: str
    headers: Mapping[str, str] = field(default_factory=dict)


@runtime_checkable
class HttpTransport(Protocol):
    """Minimal HTTP transport contract used by the exchange client."""

    def request(
        self,
        method: str,
        url: str,
        params: Mapping[str, object],
        headers: Mapping[str, str],
        timeout: float,
    ) -> HttpResponse:
        """Perform one HTTP request.

        Args:
            method: HTTP method such as ``GET`` or ``POST``.
            url: Absolute URL without a query string.
            params: Query or form parameters.
            headers: Request headers.
            timeout: Per-request timeout in seconds.

        Returns:
            The response, including non-2xx statuses.

        Raises:
            ExchangeTimeoutError: When the request times out.
            ExchangeTransportError: On any other network-level failure.
        """
        ...


class UrllibHttpTransport:
    """Standard-library ``urllib`` implementation of :class:`HttpTransport`."""

    def __init__(self, *, default_timeout: float = 10.0) -> None:
        self._default_timeout = default_timeout

    def request(
        self,
        method: str,
        url: str,
        params: Mapping[str, object],
        headers: Mapping[str, str],
        timeout: float,
    ) -> HttpResponse:
        """Perform the request with ``urllib.request``.

        Signed parameters are sent in the form body for write methods and in
        the query string for read methods, matching the Binance REST API.
        """
        query = encode_params(params) if params else ""
        request_headers = dict(headers)
        data: bytes | None = None
        target = url

        if method.upper() in {"POST", "PUT", "DELETE"}:
            data = query.encode("utf-8")
            request_headers.setdefault(
                "Content-Type", "application/x-www-form-urlencoded"
            )
        elif query:
            target = f"{url}?{query}"

        request = urllib.request.Request(
            target, data=data, headers=request_headers, method=method.upper()
        )
        effective_timeout = timeout or self._default_timeout

        try:
            with urllib.request.urlopen(request, timeout=effective_timeout) as response:
                body = response.read().decode("utf-8", "replace")
                return HttpResponse(
                    status=int(response.status),
                    body=body,
                    headers=dict(response.headers),
                )
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace")
            except OSError:  # pragma: no cover - defensive
                body = ""
            return HttpResponse(
                status=int(exc.code),
                body=body,
                headers=dict(exc.headers or {}),
            )
        except (socket.timeout, TimeoutError):
            raise ExchangeTimeoutError(NETWORK_FAILURE_MESSAGE) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ExchangeTimeoutError(NETWORK_FAILURE_MESSAGE) from None
            raise ExchangeTransportError(NETWORK_FAILURE_MESSAGE) from None
        except OSError:
            raise ExchangeTransportError(NETWORK_FAILURE_MESSAGE) from None
