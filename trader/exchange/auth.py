"""Testnet credentials and Binance request signing.

Credentials come only from dedicated environment variables:

    BINANCE_TESTNET_API_KEY
    BINANCE_TESTNET_API_SECRET

The existing ``BINANCE_API_KEY`` / ``BINANCE_API_SECRET`` settings are *not*
used here. Keeping testnet keys separate prevents a production key from
being sent to the testnet by accident (and vice versa).

Signed requests follow the Binance USDⓈ-M Futures specification: the query
string is percent-encoded (RFC 3986), signed with HMAC SHA256 using the API
secret as the key, and the lowercase hex signature is appended last.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import quote, urlencode

from trader.exchange.errors import ExchangeConfigurationError

ENV_API_KEY = "BINANCE_TESTNET_API_KEY"
ENV_API_SECRET = "BINANCE_TESTNET_API_SECRET"

_REDACTED = "***"
_PUBLIC_PARAMS = frozenset({"signature"})


def encode_params(params: Mapping[str, object]) -> str:
    """Return a deterministic, RFC 3986 percent-encoded query string.

    Parameters are sorted by name so the exact same query string is used
    for both signing and transmission.

    Args:
        params: Query or body parameters.

    Returns:
        The encoded query string.
    """
    items = [(str(key), str(value)) for key, value in params.items()]
    return urlencode(sorted(items), quote_via=quote, safe="")


def sign_params(secret: str, params: Mapping[str, object]) -> str:
    """Return the HMAC SHA256 hex signature for ``params``.

    Args:
        secret: The API secret. Used as the HMAC key, never transmitted.
        params: Parameters to sign (without ``signature``).

    Returns:
        The lowercase hex signature.

    Raises:
        ExchangeConfigurationError: When the secret is empty.
    """
    if not secret:
        raise ExchangeConfigurationError("An API secret is required for signing.")
    payload = encode_params(params)
    return hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _looks_secret(value: str) -> bool:
    """Return True for values that must never appear in an error message."""
    return bool(value) and value not in _PUBLIC_PARAMS


@dataclass(frozen=True)
class BinanceCredentials:
    """A Binance Futures testnet API key / secret pair.

    The dataclass' repr and str are redacted, so an accidental log line or
    exception message cannot expose the key or the secret.

    Attributes:
        api_key: The testnet API key (sent in the ``X-MBX-APIKEY`` header).
        api_secret: The testnet API secret (used only for signing).
    """

    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)

    def __post_init__(self) -> None:
        key = (self.api_key or "").strip()
        secret = (self.api_secret or "").strip()
        if not key or not secret:
            raise ExchangeConfigurationError(
                f"{ENV_API_KEY} and {ENV_API_SECRET} must both be set to use "
                "Binance Futures testnet execution."
            )
        object.__setattr__(self, "api_key", key)
        object.__setattr__(self, "api_secret", secret)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BinanceCredentials:
        """Build credentials from the environment.

        Args:
            env: Optional mapping to read instead of ``os.environ``.

        Returns:
            The configured credentials.

        Raises:
            ExchangeConfigurationError: When either variable is missing.
        """
        source = os.environ if env is None else env
        return cls(
            api_key=source.get(ENV_API_KEY, ""),
            api_secret=source.get(ENV_API_SECRET, ""),
        )

    def headers(self) -> dict[str, str]:
        """Return the authentication header for signed/public requests."""
        return {"X-MBX-APIKEY": self.api_key}

    def redact(self, message: str) -> str:
        """Remove this key and secret from ``message``.

        Args:
            message: A message that may echo request data.

        Returns:
            The message with any credential value replaced by ``***``.
        """
        safe = str(message)
        for value in (self.api_secret, self.api_key):
            if _looks_secret(value):
                safe = safe.replace(value, _REDACTED)
        return safe

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return f"BinanceCredentials(api_key={_REDACTED}, api_secret={_REDACTED})"

    def __str__(self) -> str:  # pragma: no cover - defensive
        return self.__repr__()
