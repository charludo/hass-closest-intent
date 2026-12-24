from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from homeassistant.exceptions import ServiceValidationError

CUSTOM_COMPONENTS = Path(__file__).resolve().parent.parent / "custom_components"

sys.path.insert(0, str(CUSTOM_COMPONENTS))
integration = importlib.import_module("closest_intent")
FollowUpError = importlib.import_module("closest_intent.followup").FollowUpError


class _Services:
    def __init__(self) -> None:
        self.handlers: dict[str, object] = {}

    def has_service(self, domain: str, name: str) -> bool:
        return name in self.handlers

    def async_register(self, domain: str, name: str, handler, **_) -> None:
        self.handlers[name] = handler


class _Agent:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def expect(self, key, answer_set, variables, reprompt, language) -> None:
        if answer_set == "nope":
            raise FollowUpError("unknown_answer_set", name=answer_set)
        self.calls.append(("expect", key, answer_set, variables, reprompt, language))

    def clear(self, key) -> None:
        self.calls.append(("clear", key))


def _handlers(agents: dict[str, _Agent]):
    hass = SimpleNamespace(
        services=_Services(),
        data={integration.DOMAIN: {integration.KEY_AGENT_INSTANCES: agents}},
    )
    integration._async_register_services(hass)
    return hass.services.handlers


def _call(**data) -> SimpleNamespace:
    return SimpleNamespace(data=data)


@pytest.mark.asyncio
async def test_expect_passes_the_call_on_to_the_agent():
    agent = _Agent()
    handlers = _handlers({"entry": agent})
    await handlers["expect"](
        _call(satellite="assist_satellite.kitchen", answer_set="s", variables={"a": "b"})
    )
    assert agent.calls == [("expect", "assist_satellite.kitchen", "s", {"a": "b"}, None, None)]


@pytest.mark.asyncio
async def test_expect_takes_the_language_of_the_call():
    agent = _Agent()
    handlers = _handlers({"entry": agent})
    await handlers["expect"](
        _call(satellite="assist_satellite.kitchen", answer_set="s", language="en")
    )
    assert agent.calls[0][-1] == "en"


@pytest.mark.asyncio
async def test_expect_turns_a_follow_up_error_into_a_translated_error():
    handlers = _handlers({"entry": _Agent()})
    with pytest.raises(ServiceValidationError) as error:
        await handlers["expect"](_call(satellite="assist_satellite.kitchen", answer_set="nope"))
    assert error.value.translation_key == "unknown_answer_set"
    assert error.value.translation_placeholders == {"name": "nope"}


@pytest.mark.asyncio
async def test_clear_reaches_the_agent_of_the_entry():
    first, second = _Agent(), _Agent()
    handlers = _handlers({"one": first, "two": second})
    await handlers["clear"](_call(key="assist_satellite.kitchen", entry_id="two"))
    assert (first.calls, second.calls) == ([], [("clear", "assist_satellite.kitchen")])


@pytest.mark.asyncio
async def test_an_unknown_entry_id_is_a_translated_error():
    handlers = _handlers({"one": _Agent()})
    with pytest.raises(ServiceValidationError) as error:
        await handlers["clear"](_call(key="x", entry_id="two"))
    assert error.value.translation_key == "unknown_entry_id"
    assert error.value.translation_placeholders == {"entry_id": "two"}


@pytest.mark.asyncio
async def test_a_service_without_an_agent_is_a_translated_error():
    handlers = _handlers({})
    with pytest.raises(ServiceValidationError) as error:
        await handlers["clear"](_call(key="x"))
    assert error.value.translation_key == "no_agent"


def test_every_error_a_service_can_raise_has_a_translation() -> None:
    strings = json.loads((CUSTOM_COMPONENTS / "closest_intent" / "strings.json").read_text())
    for key in (
        "no_agent",
        "unknown_answer_set",
        "missing_variable",
        "unknown_entry_id",
        "follow_ups_disabled",
    ):
        assert key in strings["exceptions"]
