"""Tests for the JRiver Media Center provider setup flow."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME, CONF_VERIFY_SSL
from music_assistant.models.setup_flow import SetupFlowError
from music_assistant.providers.jriver_player.constants import CONF_ACCESS_KEY, CONF_URL
from music_assistant.providers.jriver_player.setup_flow import run_setup


async def test_setup_flow_normalizes_url_and_finishes() -> None:
    """Valid host/IP input is normalized to a full MCWS base URL before finishing."""
    session = MagicMock()
    session.context.setup_data = {}
    session.form = AsyncMock(
        return_value={
            CONF_URL: "192.168.1.50",
            CONF_USERNAME: "admin",
            CONF_PASSWORD: "secret",
            CONF_ACCESS_KEY: "",
            CONF_VERIFY_SSL: True,
        }
    )
    session.finish = AsyncMock()

    await run_setup(session)

    session.finish.assert_awaited_once()
    saved = session.finish.call_args.args[0]
    assert saved[CONF_URL] == "http://192.168.1.50:52199"
    assert saved[CONF_USERNAME] == "admin"
    assert saved[CONF_PASSWORD] == "secret"


async def test_setup_flow_retries_on_invalid_url_and_finish_error() -> None:
    """Invalid URLs re-prompt with an inline field error, and finish errors surface on base."""
    session = MagicMock()
    session.context.setup_data = {}
    session.form = AsyncMock(
        side_effect=[
            {CONF_URL: "ftp://bad"},
            {CONF_URL: "http://jriver.local:52199"},
            {CONF_URL: "https://jriver.local:443"},
        ]
    )
    session.finish = AsyncMock(side_effect=[SetupFlowError("cannot_connect"), None])

    await run_setup(session)

    assert session.form.await_count == 3
    # Second prompt carries the URL validation error.
    assert session.form.call_args_list[1].kwargs["errors"] == {CONF_URL: "invalid_url"}
    # Third prompt carries the SetupFlowError on "base".
    assert isinstance(session.form.call_args_list[2].kwargs["errors"]["base"], SetupFlowError)
    assert session.finish.await_count == 2
