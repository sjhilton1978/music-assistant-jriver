"""Setup flow for the JRiver Media Center music provider."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from music_assistant_models.config_entries import ConfigEntry, ConfigValueType
from music_assistant_models.enums import ConfigEntryType

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME, CONF_VERIFY_SSL
from music_assistant.models.setup_flow import SetupFlowError

from .client import normalize_server_url
from .constants import CONF_ACCESS_KEY, CONF_URL

if TYPE_CHECKING:
    from music_assistant.models.setup_flow import SetupSession

_ENTRIES = (
    ConfigEntry(key=CONF_URL, type=ConfigEntryType.STRING, required=True),
    ConfigEntry(key=CONF_USERNAME, type=ConfigEntryType.STRING, required=False),
    ConfigEntry(key=CONF_PASSWORD, type=ConfigEntryType.SECURE_STRING, required=False),
    ConfigEntry(
        key=CONF_ACCESS_KEY,
        type=ConfigEntryType.SECURE_STRING,
        required=False,
        advanced=True,
    ),
    ConfigEntry(
        key=CONF_VERIFY_SSL,
        type=ConfigEntryType.BOOLEAN,
        required=False,
        advanced=True,
        default_value=True,
    ),
)


async def run_setup(session: SetupSession) -> None:
    """
    Run the setup flow: collect JRiver MCWS connection details and create the music provider.

    :param session: Active setup flow session.
    """
    errors: dict[str, str | SetupFlowError] | None = None
    setup_data: dict[str, ConfigValueType] = dict(session.context.setup_data)
    while True:
        entries = [
            replace(entry, value=setup_data.get(entry.key, entry.value)) for entry in _ENTRIES
        ]
        submitted = await session.form(entries, step_id="user", errors=errors, last_step=True)
        setup_data.update(submitted)
        raw_url = str(setup_data.get(CONF_URL) or "")
        try:
            setup_data[CONF_URL] = normalize_server_url(raw_url)
        except ValueError:
            errors = {CONF_URL: "invalid_url"}
            continue
        try:
            await session.finish(setup_data)
            return
        except SetupFlowError as err:
            errors = {"base": err}
