"""Tests for exchange mode selection (Task 35).

PAPER must stay the default, TESTNET must be explicit, and real-money LIVE
must remain unavailable.
"""

from __future__ import annotations

import pytest

from config.settings import Settings, settings
from trader.exchange.auth import BinanceCredentials
from trader.exchange.backend import (
    BinanceFuturesTestnetBackend,
    MODE_PAPER,
    MODE_TESTNET,
    create_testnet_backend,
    select_execution_mode,
)
from trader.exchange.errors import (
    ExchangeConfigurationError,
    LiveExecutionForbiddenError,
)
from trader.exchange.transport import HttpResponse

CREDS = BinanceCredentials(api_key="k", api_secret="s")


class _EmptyTransport:
    def request(self, method, url, params, headers, timeout) -> HttpResponse:
        raise AssertionError("Mode selection must not contact the exchange.")


def test_paper_remains_the_default_execution_mode() -> None:
    assert Settings.EXECUTION_MODE == "PAPER"
    assert Settings.is_paper_mode() is True
    assert Settings.is_testnet_mode() is False
    assert Settings.is_live_mode() is False
    assert select_execution_mode(settings) == MODE_PAPER


def test_testnet_mode_is_recognised_and_never_treated_as_live(monkeypatch) -> None:
    monkeypatch.setattr(Settings, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(Settings, "PAPER_TRADING", False)
    assert Settings.is_execution_mode_valid() is True
    assert Settings.is_testnet_mode() is True
    assert Settings.is_live_mode() is False
    assert Settings.execution_mode_is_safe_for_current_intent() is True
    assert select_execution_mode(settings) == MODE_TESTNET


def test_testnet_with_paper_trading_enabled_is_an_unsafe_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(Settings, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(Settings, "PAPER_TRADING", True)
    assert Settings.execution_mode_is_safe_for_current_intent() is False


def test_testnet_backend_requires_explicit_testnet_mode() -> None:
    with pytest.raises(ExchangeConfigurationError):
        create_testnet_backend(
            credentials=CREDS, transport=_EmptyTransport(), settings_obj=Settings
        )


def test_testnet_backend_requires_paper_trading_disabled(monkeypatch) -> None:
    monkeypatch.setattr(Settings, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(Settings, "PAPER_TRADING", True)
    with pytest.raises(ExchangeConfigurationError, match="PAPER_TRADING=false"):
        create_testnet_backend(
            credentials=CREDS, transport=_EmptyTransport(), settings_obj=Settings
        )


def test_explicit_testnet_configuration_builds_the_backend(monkeypatch) -> None:
    monkeypatch.setattr(Settings, "EXECUTION_MODE", "TESTNET")
    monkeypatch.setattr(Settings, "PAPER_TRADING", False)
    backend = create_testnet_backend(
        credentials=CREDS,
        transport=_EmptyTransport(),
        settings_obj=Settings,
    )
    assert isinstance(backend, BinanceFuturesTestnetBackend)
    assert backend.client.base_url == "https://testnet.binancefuture.com"
    assert backend.get_open_positions() == ()


def test_live_mode_is_unavailable_and_refused(monkeypatch) -> None:
    monkeypatch.setattr(Settings, "EXECUTION_MODE", "LIVE")
    assert Settings.is_live_mode() is False
    with pytest.raises(LiveExecutionForbiddenError):
        select_execution_mode(settings)
    with pytest.raises(LiveExecutionForbiddenError):
        create_testnet_backend(
            credentials=CREDS, transport=_EmptyTransport(), settings_obj=Settings
        )


def test_unknown_mode_is_refused() -> None:
    class _UnknownMode:
        EXECUTION_MODE = "SIDEWAYS"
        PAPER_TRADING = False
        _LIVE_EXECUTION_MODES = ()

        @classmethod
        def is_execution_mode_valid(cls) -> bool:
            return False

    with pytest.raises(ExchangeConfigurationError):
        select_execution_mode(_UnknownMode)
