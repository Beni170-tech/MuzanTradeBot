"""Tests for Binance testnet credentials, signing and HTTP transport."""

from __future__ import annotations

import hashlib
import hmac
import socket
import urllib.error

import pytest

from trader.exchange.auth import (
    ENV_API_KEY,
    ENV_API_SECRET,
    BinanceCredentials,
    encode_params,
    sign_params,
)
from trader.exchange.errors import ExchangeConfigurationError, ExchangeTimeoutError
from trader.exchange.transport import UrllibHttpTransport


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

def test_credentials_are_read_from_dedicated_testnet_env_vars() -> None:
    creds = BinanceCredentials.from_env(
        {ENV_API_KEY: "testnet-key", ENV_API_SECRET: "testnet-secret"}
    )
    assert creds.api_key == "testnet-key"
    assert creds.api_secret == "testnet-secret"
    assert creds.headers() == {"X-MBX-APIKEY": "testnet-key"}


def test_production_binance_keys_are_not_reused_for_testnet() -> None:
    # A live key pair must not silently become testnet credentials.
    with pytest.raises(ExchangeConfigurationError):
        BinanceCredentials.from_env(
            {"BINANCE_API_KEY": "live-key", "BINANCE_API_SECRET": "live-secret"}
        )


@pytest.mark.parametrize(
    "key,secret",
    [("", ""), ("key", ""), ("", "secret"), ("   ", "   ")],
)
def test_invalid_credentials_are_rejected(key: str, secret: str) -> None:
    with pytest.raises(ExchangeConfigurationError):
        BinanceCredentials(api_key=key, api_secret=secret)


def test_credentials_never_appear_in_repr_or_str() -> None:
    creds = BinanceCredentials(api_key="key-123", api_secret="secret-456")
    assert "key-123" not in repr(creds)
    assert "secret-456" not in repr(creds)
    assert "secret-456" not in str(creds)
    assert creds.redact("boom key-123 secret-456") == "boom *** ***"


# ---------------------------------------------------------------------------
# Signing
# ---------------------------------------------------------------------------

def test_encode_params_is_sorted_and_rfc3986_encoded() -> None:
    encoded = encode_params({"b": "x y/z", "a": 1})
    assert encoded == "a=1&b=x%20y%2Fz"


def test_sign_params_matches_independent_hmac_sha256() -> None:
    params = {"symbol": "BTCUSDT", "side": "BUY", "timestamp": 1700000000000}
    expected = hmac.new(
        b"top-secret",
        encode_params(params).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert sign_params("top-secret", params) == expected


def test_sign_params_is_order_independent() -> None:
    first = sign_params("s", {"a": 1, "b": 2})
    second = sign_params("s", {"b": 2, "a": 1})
    assert first == second


def test_sign_params_requires_a_secret() -> None:
    with pytest.raises(ExchangeConfigurationError):
        sign_params("", {"a": 1})


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def test_transport_maps_socket_timeout_to_exchange_timeout(monkeypatch) -> None:
    def _raise(*args, **kwargs):
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr("urllib.request.urlopen", _raise)
    transport = UrllibHttpTransport()
    with pytest.raises(ExchangeTimeoutError) as excinfo:
        transport.request("GET", "https://testnet.binancefuture.com/x", {}, {}, 1.0)
    # No URL, query string or credential leaks into the message.
    assert "testnet.binancefuture.com" not in str(excinfo.value)


def test_transport_returns_http_error_response_instead_of_raising(monkeypatch) -> None:
    class _HTTPError(urllib.error.HTTPError):
        def read(self, *args, **kwargs):
            return b'{"code": -2015, "msg": "bad signature"}'

    def _raise(*args, **kwargs):
        raise _HTTPError(
            "https://testnet.binancefuture.com/x", 401, "Unauthorized", {}, None
        )

    monkeypatch.setattr("urllib.request.urlopen", _raise)
    response = UrllibHttpTransport().request(
        "POST", "https://testnet.binancefuture.com/x", {"a": 1}, {}, 1.0
    )
    assert response.status == 401
    assert "bad signature" in response.body
