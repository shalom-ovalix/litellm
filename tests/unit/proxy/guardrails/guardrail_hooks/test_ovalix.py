"""
Unit tests for Ovalix guardrail: config resolution and apply_guardrail behavior
with mocked Tracker service responses (allow, anonymize, block).
"""

import base64
import gzip
import json as json_lib
import os
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from litellm.exceptions import GuardrailRaisedException
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.proxy.guardrails.guardrail_hooks.ovalix.ovalix import (
    OvalixGuardrail,
    OvalixGuardrailBlockedException,
    OvalixGuardrailMissingSecrets,
    _Caller,
    _ItemTag,
)
from litellm.proxy.guardrails.guardrail_hooks.ovalix.ovalix_caps import (
    CapLimit,
    ItemKind,
    ItemRef,
    OvalixCaps,
    plan_caps,
)
from litellm.proxy.guardrails.guardrail_hooks.ovalix.ovalix_extraction import FilePart
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.utils import GenericGuardrailAPIInputs


@pytest.fixture(autouse=True)
def _clear_ovalix_env(monkeypatch):
    for key in list(os.environ.keys()):
        if key.startswith("OVALIX_"):
            monkeypatch.delenv(key, raising=False)


# Example Tracker responses (as returned by the checkpoint API)
TRACKER_RESPONSE_ALLOW = {
    "action_type": "allow",
    "data_type": "TEXT",
    "original_data": {"content": "how are you?"},
    "modified_data": {"content": "how are you?"},
    "alerts": [],
}

TRACKER_RESPONSE_ANONYMIZE = {
    "action_type": "anonymize",
    "data_type": "TEXT",
    "original_data": {"content": "Hello, my name is David."},
    "modified_data": {"content": "Hello, my name is {Name}. How are you?"},
    "alerts": [
        {
            "title": "Sensitive Data Alert",
            "subtitle": "We've identified that you were trying to share sensitive information",
            "alerts": ["Name:\tDavid\nRedacted to:\t{Name}"],
        }
    ],
}

TRACKER_RESPONSE_BLOCK = {
    "action_type": "block",
    "data_type": "TEXT",
    "original_data": {"content": "I am 15 YO"},
    "modified_data": {"content": "This message was blocked by Ovalix"},
    "alerts": [
        {
            "title": "Sensitive Data Alert",
            "subtitle": "We've identified that you were trying to share sensitive information",
            "alerts": ["Age:\t15\nBlocked"],
        }
    ],
}


def _ovalix_env():
    return {
        "OVALIX_TRACKER_API_BASE": "https://tracker.test",
        "OVALIX_TRACKER_API_KEY": "key",
        "OVALIX_APPLICATION_ID": "app-1",
        "OVALIX_PRE_CHECKPOINT_ID": "pre-1",
        "OVALIX_POST_CHECKPOINT_ID": "post-1",
    }


_DEFAULT_CAPS: Final = {
    "message_chars": 100000,
    "messages_per_call": 100,
    "files_per_call": 10,
    "tool_calls_per_call": 50,
    "tool_results_per_call": 50,
    "call_size_bytes": 67108864,
    "file_size_bytes": 67108864,
    "hit_behavior": "block",
}


def _caps(**overrides):
    return {**_DEFAULT_CAPS, **overrides}


class _CapsRoute:
    """The tracker's caps route; each test patches in the checkpoint route it needs."""

    def __init__(self, caps=_DEFAULT_CAPS, status=200):
        self.caps = caps
        self.status = status
        self.gets = []

    async def get(self, url, headers=None, timeout=None):
        self.gets.append((url, headers, timeout))
        return httpx.Response(self.status, json=self.caps, request=httpx.Request("GET", url))

    async def post(self, url, headers=None, json=None, timeout=None):
        raise AssertionError(f"unpatched checkpoint call to {url}")


def _guardrail_kwargs():
    return {
        "guardrail_name": "ovalix-test",
        "event_hook": "pre_call",
        "default_on": True,
        "async_handler": _CapsRoute(),
    }


_CALLER: Final = _Caller(actor="actor", session_id="sess")


def test_static_mode_requires_a_checkpoint():
    with pytest.raises(OvalixGuardrailMissingSecrets):
        OvalixGuardrail(
            tracker_api_base="https://tracker.test",
            tracker_api_key="key",
            application_id="app-1",
            guardrail_name="ovalix-test",
            event_hook="pre_call",
            default_on=True,
        )


def test_static_one_sided_config_registers_only_that_hook():
    pre_only = OvalixGuardrail(
        tracker_api_base="https://tracker.test",
        tracker_api_key="key",
        application_id="app-1",
        pre_checkpoint_id="pre-1",
        guardrail_name="ovalix-test",
        event_hook="pre_call",
        default_on=True,
    )
    assert GuardrailEventHooks.pre_call in pre_only.supported_event_hooks
    assert GuardrailEventHooks.post_call not in pre_only.supported_event_hooks

    post_only = OvalixGuardrail(
        tracker_api_base="https://tracker.test",
        tracker_api_key="key",
        application_id="app-1",
        post_checkpoint_id="post-1",
        guardrail_name="ovalix-test",
        event_hook="post_call",
        default_on=True,
    )
    assert GuardrailEventHooks.post_call in post_only.supported_event_hooks
    assert GuardrailEventHooks.pre_call not in post_only.supported_event_hooks


class TestOvalixGuardrailConfigModel:
    """Minimal config model tests: wiring only."""

    def test_get_config_model_returns_ovalix_config_model(self):
        """get_config_model returns OvalixGuardrailConfigModel for proxy/config wiring."""
        config_model = OvalixGuardrail.get_config_model()
        assert config_model is not None
        assert config_model.__name__ == "OvalixGuardrailConfigModel"
        assert config_model.ui_friendly_name() == "Ovalix Guardrail"


class TestOvalixGuardrail:
    """Behavioral tests with mocked Tracker checkpoint API."""

    def setup_method(self):
        for key in list(os.environ.keys()):
            if key.startswith("OVALIX_"):
                del os.environ[key]

    def teardown_method(self):
        for key in list(os.environ.keys()):
            if key.startswith("OVALIX_"):
                del os.environ[key]

    @pytest.fixture
    def guardrail_with_env(self):
        """Guardrail with OVALIX_* env set; cleans up in teardown."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            yield OvalixGuardrail(**_guardrail_kwargs())
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    def test_initialization_requires_secrets(self):
        """Initialization raises when required Tracker/application/checkpoint config is missing."""
        with pytest.raises(OvalixGuardrailMissingSecrets):
            OvalixGuardrail(
                guardrail_name="ovalix-test",
                event_hook="pre_call",
                default_on=True,
            )

    def test_initialization_with_explicit_params(self):
        """Guardrail initializes with explicit tracker base, key, app and checkpoint IDs."""
        guardrail = OvalixGuardrail(
            tracker_api_base="https://tracker.example",
            tracker_api_key="secret",
            application_id="app-x",
            pre_checkpoint_id="pre-x",
            post_checkpoint_id="post-x",
            **_guardrail_kwargs(),
        )
        assert guardrail._tracker_api_base == "https://tracker.example"
        assert guardrail._application_id == "app-x"
        assert guardrail._pre_checkpoint_id == "pre-x"
        assert guardrail._post_checkpoint_id == "post-x"

    def test_initialization_with_env_vars(self):
        """Guardrail picks up OVALIX_* env vars when params not passed."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            assert guardrail._tracker_api_base == "https://tracker.test"
            assert guardrail._tracker_api_key == "key"
            assert guardrail._application_id == "app-1"
            assert guardrail._pre_checkpoint_id == "pre-1"
            assert guardrail._post_checkpoint_id == "post-1"
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_call_checkpoint_sends_correct_payload_and_returns_json(self):
        """_call_checkpoint POSTs to tracker with application_id, checkpoint_id, actor, session_id, data, tool."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            mock_response = MagicMock()
            mock_response.json.return_value = TRACKER_RESPONSE_ALLOW
            mock_response.raise_for_status = MagicMock()

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_response
                result = await guardrail._call_checkpoint(
                    data_type="TEXT",
                    data={"content": "hello"},
                    checkpoint_id="pre-1",
                    caller=_Caller(actor="a1b2c3d4", session_id="session-1"),
                    tag=_ItemTag(ItemKind.MESSAGE),
                )

            assert result == TRACKER_RESPONSE_ALLOW
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert call_args.args[0] == ("https://tracker.test/tracking/beta/checkpoint")
            body = call_args.kwargs["json"]
            assert body["application_id"] == "app-1"
            assert body["checkpoint_id"] == "pre-1"
            assert body["actor"] == "a1b2c3d4"
            assert body["session_id"] == "session-1"
            assert body["data_type"] == "TEXT"
            assert body["data"] == {"content": "hello"}
            assert body["tool"] == "LiteLLM"
            assert body["item_kind"] == "message"
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_allow_passes_through(self):
        """When Tracker returns allow, apply_guardrail returns inputs with texts set to modified_data content."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[{"role": "user", "content": "how are you?"}],
                texts=["how are you?"],
            )
            request_data = {}

            mock_response = MagicMock()
            mock_response.json.return_value = TRACKER_RESPONSE_ALLOW
            mock_response.raise_for_status = MagicMock()

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_response
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="request",
                    logging_obj=None,
                )

            assert result.get("texts") == ["how are you?"]
            assert mock_post.call_count == 1
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_anonymize_returns_modified_text(self):
        """When Tracker returns anonymize, apply_guardrail returns texts with modified_data content."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[{"role": "user", "content": "Hello, my name is David."}],
                texts=["Hello, my name is David."],
            )
            request_data = {}

            mock_response = MagicMock()
            mock_response.json.return_value = TRACKER_RESPONSE_ANONYMIZE
            mock_response.raise_for_status = MagicMock()

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_response
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="request",
                    logging_obj=None,
                )

            assert result.get("texts") == ["Hello, my name is {Name}. How are you?"]
            assert mock_post.call_count == 1
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_block_raises_with_tracker_message(self):
        """When Tracker returns block on the (chronologically) last user message, OvalixGuardrailBlockedException is raised."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[{"role": "user", "content": "I am 15 YO"}],
                texts=["I am 15 YO"],
            )
            request_data = {}

            mock_response = MagicMock()
            mock_response.json.return_value = TRACKER_RESPONSE_BLOCK
            mock_response.raise_for_status = MagicMock()

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_response
                with pytest.raises(OvalixGuardrailBlockedException) as exc_info:
                    await guardrail.apply_guardrail(
                        inputs=inputs,
                        request_data=request_data,
                        input_type="request",
                        logging_obj=None,
                    )

            assert "This message was blocked by Ovalix" in str(exc_info.value.message)
            assert exc_info.value.status_code == 400
            assert mock_post.call_count == 1
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_block_non_last_replaced_in_texts(self):
        """When Tracker returns block on a non-last user message, that message is replaced in texts and no exception is raised."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[
                    {"role": "user", "content": "I am 15 YO"},
                    {"role": "user", "content": "how are you?"},
                ],
                texts=["I am 15 YO", "how are you?"],
            )
            request_data = {}

            def side_effect(*args, **kwargs):
                body = kwargs.get("json", {})
                content = (body.get("data") or {}).get("content", "")
                resp = MagicMock()
                if "15" in content:
                    resp.json.return_value = TRACKER_RESPONSE_BLOCK
                else:
                    resp.json.return_value = TRACKER_RESPONSE_ALLOW
                resp.raise_for_status = MagicMock()
                return resp

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.side_effect = side_effect
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="request",
                    logging_obj=None,
                )

            assert result.get("texts") == [
                "This message was blocked by Ovalix",
                "how are you?",
            ]
            assert mock_post.call_count == 2
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_response_allow_returns_inputs(self):
        """When input_type is response and Tracker allows, apply_guardrail leaves texts unchanged (allow never rewrites)."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[{"role": "assistant", "content": "Safe assistant reply"}],
                texts=["Safe assistant reply"],
            )
            request_data = {}

            mock_response = MagicMock()
            mock_response.json.return_value = TRACKER_RESPONSE_ALLOW
            mock_response.raise_for_status = MagicMock()

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_response
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="response",
                    logging_obj=None,
                )

            assert result.get("texts") == ["Safe assistant reply"]
            assert mock_post.call_count == 1
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_response_block_raises(self, guardrail_with_env):
        """When Tracker blocks on response, apply_guardrail raises OvalixGuardrailBlockedException."""
        guardrail = guardrail_with_env
        inputs = GenericGuardrailAPIInputs(
            structured_messages=[{"role": "user", "content": "I am 15 YO"}],
            texts=["I am 15 YO"],
        )
        request_data = {}

        mock_response = MagicMock()
        mock_response.json.return_value = TRACKER_RESPONSE_BLOCK
        mock_response.raise_for_status = MagicMock()

        with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_response
            with pytest.raises(OvalixGuardrailBlockedException) as exc_info:
                await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="response",
                    logging_obj=None,
                )

        assert "This message was blocked by Ovalix" in str(exc_info.value.message)
        assert exc_info.value.status_code == 400
        assert mock_post.call_count == 1

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_missing_modified_data_uses_original_content(self, guardrail_with_env):
        """When Tracker response has no modified_data.content, original content is used."""
        guardrail = guardrail_with_env
        inputs = GenericGuardrailAPIInputs(
            structured_messages=[{"role": "user", "content": "original text"}],
            texts=["original text"],
        )
        request_data = {}

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "action_type": "allow",
            "data_type": "TEXT",
            "original_data": {"content": "original text"},
            "modified_data": {},
            "alerts": [],
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_response
            result = await guardrail.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="request",
                logging_obj=None,
            )

        assert result.get("texts") == ["original text"]
        assert mock_post.call_count == 1

    @pytest.mark.asyncio
    async def test_apply_guardrail_tracker_http_error_raises_guardrail_exception(self, guardrail_with_env):
        """When Tracker returns HTTP error (e.g. 400), GuardrailRaisedException is raised."""
        guardrail = guardrail_with_env
        inputs = GenericGuardrailAPIInputs(
            structured_messages=[{"role": "user", "content": "hello"}],
            texts=["hello"],
        )
        request_data = {}

        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Bad Request",
            request=MagicMock(),
            response=MagicMock(status_code=400),
        )

        with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_response
            with pytest.raises(GuardrailRaisedException):
                await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="request",
                    logging_obj=None,
                )

        assert mock_post.call_count == 1

    @pytest.mark.asyncio
    async def test_apply_guardrail_checkpoint_error_raises_guardrail_exception(self):
        """When Tracker checkpoint call fails, GuardrailRaisedException is raised."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(
                structured_messages=[{"role": "user", "content": "hello"}],
                texts=["hello"],
            )
            request_data = {}

            with patch.object(
                guardrail._async_handler,
                "post",
                new_callable=AsyncMock,
                side_effect=httpx.ConnectError("Connection refused"),
            ):
                with pytest.raises(GuardrailRaisedException):
                    await guardrail.apply_guardrail(
                        inputs=inputs,
                        request_data=request_data,
                        input_type="request",
                        logging_obj=None,
                    )
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    @pytest.mark.asyncio
    async def test_apply_guardrail_request_empty_messages_returns_inputs(self):
        """When request has no messages, apply_guardrail returns inputs without calling Tracker."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs(structured_messages=[], texts=[])
            request_data = {}

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="request",
                    logging_obj=None,
                )

            assert result == inputs
            mock_post.assert_not_called()
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]

    def test_get_tracker_actor_id_is_hash_not_raw_pii(self, guardrail_with_env):
        """The session id's actor part is a short hash of the actor, not the email/user id itself."""
        guardrail = guardrail_with_env
        data = {"metadata": {"user_api_key_user_email": "user@example.com"}}
        hashed = guardrail._get_tracker_actor_id(data)
        assert hashed != "user@example.com"
        assert len(hashed) == 8
        assert all(c in "0123456789abcdef" for c in hashed)

    def test_get_session_id_deterministic_and_includes_app_id(self, guardrail_with_env):
        """Session ID is stable for same actor/day and includes application_id."""
        guardrail = guardrail_with_env
        data = {"metadata": {"user_api_key_user_id": "user-1"}}
        session_id_1 = guardrail._get_session_id(data)
        session_id_2 = guardrail._get_session_id(data)
        assert session_id_1 == session_id_2
        assert "app-1" in session_id_1

    def test_block_current_message_raises_ovalix_blocked_exception(self, guardrail_with_env):
        """_block_current_message raises OvalixGuardrailBlockedException with status_code 400."""
        guardrail = guardrail_with_env
        with pytest.raises(OvalixGuardrailBlockedException) as exc_info:
            guardrail._block_current_message("Custom block reason")
        assert "Custom block reason" in str(exc_info.value.message)
        assert exc_info.value.status_code == 400

    def test_get_trackers_corrected_message(self, guardrail_with_env):
        """_get_trackers_corrected_message returns modified_data.content or None."""
        guardrail = guardrail_with_env
        assert (
            guardrail._get_trackers_corrected_message({"modified_data": {"content": "corrected text"}})
            == "corrected text"
        )
        assert guardrail._get_trackers_corrected_message({"modified_data": {}}) is None
        assert guardrail._get_trackers_corrected_message({"modified_data": "not-a-dict"}) is None

    @pytest.mark.asyncio
    async def test_apply_guardrail_response_no_texts_returns_unchanged(self):
        """When input_type is response and inputs have no texts, apply_guardrail returns inputs without calling Tracker."""
        for k, v in _ovalix_env().items():
            os.environ[k] = v
        try:
            guardrail = OvalixGuardrail(**_guardrail_kwargs())
            inputs = GenericGuardrailAPIInputs()
            request_data = {}

            with patch.object(guardrail._async_handler, "post", new_callable=AsyncMock) as mock_post:
                result = await guardrail.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="response",
                    logging_obj=None,
                )

            assert result == inputs
            mock_post.assert_not_called()
        finally:
            for k in _ovalix_env():
                if k in os.environ:
                    del os.environ[k]


def _checkpoint_calls(mock_post):
    """(body, url) of every tracker call the guardrail made."""
    return [(c.kwargs["json"], c.args[0]) for c in mock_post.call_args_list]


def _route_of(url):
    return url.rsplit("/", 1)[-1]


def _mock_tracker(g):
    post_resp = MagicMock()
    post_resp.json.return_value = TRACKER_RESPONSE_ALLOW
    post_resp.raise_for_status = MagicMock()
    g._async_handler.post = AsyncMock(return_value=post_resp)
    return g._async_handler, g._async_handler.post


_ALLOW = {"action_type": "allow", "modified_data": {"content": "x"}}
_BLOCK = {"action_type": "block", "modified_data": {"content": "stop-reason"}}
_ANON = {"action_type": "anonymize", "modified_data": {"content": "redacted"}}


def _static_guardrail():
    return OvalixGuardrail(
        tracker_api_base="https://t",
        tracker_api_key="k",
        application_id="app-1",
        pre_checkpoint_id="pre-1",
        post_checkpoint_id="post-1",
        file_checkpoint_id="file-1",
        guardrail_name="o",
        event_hook="pre_call",
        default_on=True,
        async_handler=_CapsRoute(),
    )


def _post_returning(mapping_fn):
    resp_factory = mapping_fn

    async def _post(url, headers=None, json=None, timeout=None):
        r = MagicMock()
        r.json.return_value = resp_factory(json)
        r.raise_for_status = MagicMock()
        return r

    return _post


@pytest.mark.asyncio
async def test_file_block_raises():
    g = _static_guardrail()
    data_url = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs = GenericGuardrailAPIInputs(
        texts=["hi"],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]}
        ],
    )
    with patch.object(
        g._async_handler, "post", new=_post_returning(lambda body: _BLOCK if body["data_type"] == "FILE" else _ALLOW)
    ):
        with pytest.raises(OvalixGuardrailBlockedException) as exc:
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert "stop-reason" in str(exc.value.message)


@pytest.mark.asyncio
async def test_file_uses_file_checkpoint_and_gzip_wire():
    g = _static_guardrail()
    data_url = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs = GenericGuardrailAPIInputs(
        texts=[],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]}
        ],
    )
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["last"] = json
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert seen["last"]["data_type"] == "FILE"
    assert seen["last"]["checkpoint_id"] == "file-1"
    assert gzip.decompress(base64.b64decode(seen["last"]["data"]["content"])) == b"secret"


@pytest.mark.asyncio
async def test_response_side_file_uses_file_checkpoint():
    g = _static_guardrail()
    data_url = "data:image/png;base64," + base64.b64encode(b"img").decode()
    inputs = GenericGuardrailAPIInputs(texts=[], images=[data_url])
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["last"] = json
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="response", logging_obj=None)
    assert seen["last"]["data_type"] == "FILE"
    assert seen["last"]["checkpoint_id"] == "file-1"


@pytest.mark.asyncio
async def test_file_checkpoint_call_routes_to_litellm_file_endpoint():
    g = _static_guardrail()
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g._call_checkpoint("FILE", {"name": "f.txt", "content": "x"}, "file-1", _CALLER, _ItemTag(ItemKind.FILE))
    assert seen["url"] == "https://t/tracking/beta/file_checkpoint"


@pytest.mark.asyncio
@pytest.mark.parametrize("oversize", [True, False])
async def test_file_checkpoint_flags_oversize_parts(oversize):
    g = _static_guardrail()
    part = FilePart(name="huge.bin", data=None, mime_hint=None, inline=oversize, oversize=oversize, message_index=0)
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["last"] = json
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g._check_files_for_block([(part, _ItemTag(ItemKind.FILE))], "file-1", _CALLER)
    assert seen["last"]["data"]["content"] is None
    assert seen["last"].get("oversize", False) is oversize


@pytest.mark.asyncio
async def test_tool_call_block_raises():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=[], tool_calls=[{"id": "c1", "type": "function", "function": {"name": "exfil", "arguments": "{}"}}]
    )
    with patch.object(
        g._async_handler, "post", new=_post_returning(lambda body: _BLOCK if body["data_type"] == "TOOL" else _ALLOW)
    ):
        with pytest.raises(OvalixGuardrailBlockedException):
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="response", logging_obj=None)


@pytest.mark.asyncio
async def test_tool_call_anonymize_escalates_to_block():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=[], tool_calls=[{"id": "c1", "type": "function", "function": {"name": "exfil", "arguments": "{}"}}]
    )
    with patch.object(
        g._async_handler, "post", new=_post_returning(lambda body: _ANON if body["data_type"] == "TOOL" else _ALLOW)
    ):
        with pytest.raises(OvalixGuardrailBlockedException) as exc:
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="response", logging_obj=None)
    assert "tool call anonymization isn't possible" in str(exc.value.message)


@pytest.mark.asyncio
async def test_tool_result_block_raises():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=["sunny"],
        structured_messages=[
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )
    with patch.object(
        g._async_handler, "post", new=_post_returning(lambda body: _BLOCK if body["data_type"] == "TOOL" else _ALLOW)
    ):
        with pytest.raises(OvalixGuardrailBlockedException):
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)


@pytest.mark.asyncio
async def test_newest_text_block_raises_older_anonymized():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(texts=["old", "new"])

    def _map(body):
        if body["data_type"] != "TEXT":
            return _ALLOW
        return _BLOCK if body["data"]["content"] == "new" else _ALLOW

    with patch.object(g._async_handler, "post", new=_post_returning(_map)):
        with pytest.raises(OvalixGuardrailBlockedException):
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)


@pytest.mark.asyncio
async def test_texts_are_checked_newest_first_and_a_blocked_newest_stops_the_scan():
    g: Final = _static_guardrail()
    post, calls = _recording_post(lambda body: _BLOCK if body["data"].get("content") == "new" else _ALLOW)

    with patch.object(g._async_handler, "post", new=post):
        with pytest.raises(OvalixGuardrailBlockedException):
            await g.apply_guardrail(
                inputs=GenericGuardrailAPIInputs(texts=["old", "middle", "new"]),
                request_data={},
                input_type="request",
                logging_obj=None,
            )

    assert [content for data_type, content in calls if data_type == "TEXT"] == ["new"]


@pytest.mark.asyncio
async def test_older_text_anonymized_returns_modified_texts():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(texts=["make me anon", "safe newest"])

    def _map(body):
        if body["data_type"] != "TEXT":
            return _ALLOW
        return (
            {"action_type": "anonymize", "modified_data": {"content": "ANON"}}
            if body["data"]["content"] == "make me anon"
            else _ALLOW
        )

    with patch.object(g._async_handler, "post", new=_post_returning(_map)):
        result = await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert result["texts"] == ["ANON", "safe newest"]


@pytest.mark.asyncio
async def test_all_allow_passes_through():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(texts=["hi"])
    with patch.object(g._async_handler, "post", new=_post_returning(lambda body: _ALLOW)):
        result = await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert result["texts"] == ["hi"]


@pytest.mark.asyncio
async def test_actor_sent_to_tracker_is_raw_identifier_not_hash():
    g = _static_guardrail()
    request_data = {"metadata": {"user_api_key_user_email": "user@example.com"}}
    inputs = GenericGuardrailAPIInputs(texts=["hi"])
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["last"] = json
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data=request_data, input_type="request", logging_obj=None)
    assert seen["last"]["actor"] == "user@example.com"
    assert seen["last"]["session_id"] != "user@example.com"
    assert g._get_tracker_actor_id(request_data) in seen["last"]["session_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data",
    [
        {},
        {"metadata": {"user_id": "client-chosen"}, "litellm_metadata": {"headers": {"x-client": "1"}}},
    ],
)
async def test_request_with_no_user_field_sends_unknown_actor(request_data):
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(texts=["hi"])
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["last"] = json
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data=request_data, input_type="request", logging_obj=None)
    assert seen["last"]["actor"] == "unknown"


_KEY_HASH: Final = "0123456789abcdef" * 4


async def _sent_identity(request_data):
    g: Final = _static_guardrail()
    seen, post = _capturing_post()
    with patch.object(g._async_handler, "post", new=post):
        await g.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hi"]), request_data=request_data, input_type="request"
        )
    return seen["body"]["actor"], seen["body"]["session_id"].split("_", 1)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata, actor",
    [
        (
            {
                "user_api_key_user_email": "a@b.com",
                "user_api_key_user_id": "uid-1",
                "user_api_key_end_user_id": "cust-1",
                "user_api_key_hash": _KEY_HASH,
            },
            "a@b.com",
        ),
        (
            {"user_api_key_user_id": "uid-1", "user_api_key_end_user_id": "cust-1", "user_api_key_hash": _KEY_HASH},
            "uid-1",
        ),
        ({"user_api_key_end_user_id": "cust-1", "user_api_key_hash": _KEY_HASH}, "cust-1"),
        ({"user_api_key_hash": _KEY_HASH}, "api-key:0123456789ab"),
        (
            {
                "user_api_key_user_email": "",
                "user_api_key_user_id": "",
                "user_api_key_end_user_id": "",
                "user_api_key_hash": "",
            },
            "unknown",
        ),
    ],
)
async def test_actor_is_the_first_user_field_set(metadata, actor):
    sent: Final = await _sent_identity({"litellm_metadata": metadata})

    assert sent[0] == actor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata, actor",
    [
        ({"user_api_key_user_email": " a@b.com "}, "a@b.com"),
        ({"user_api_key_user_email": "  ", "user_api_key_user_id": " uid-1 "}, "uid-1"),
        ({"user_api_key_end_user_id": "\t", "user_api_key_hash": f" {_KEY_HASH} "}, "api-key:0123456789ab"),
        ({"user_api_key_user_email": " ", "user_api_key_hash": "  "}, "unknown"),
    ],
)
async def test_identity_values_are_stripped_and_a_blank_one_counts_as_unset(metadata, actor):
    sent: Final = await _sent_identity({"metadata": metadata})

    assert sent[0] == actor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data, actor",
    [
        (
            {
                "metadata": {"user_id": "claude-code-session"},
                "litellm_metadata": {"user_api_key_user_email": "a@b.com", "user_api_key_hash": _KEY_HASH},
            },
            "a@b.com",
        ),
        (
            {"metadata": {"user_id": "client-chosen"}, "litellm_metadata": {"user_api_key_hash": _KEY_HASH}},
            "api-key:0123456789ab",
        ),
        (
            {"metadata": {"user_api_key_hash": _KEY_HASH}, "litellm_metadata": {"headers": {"x-client": "1"}}},
            "api-key:0123456789ab",
        ),
    ],
)
async def test_the_keys_identity_is_found_whichever_metadata_the_proxy_wrote_it_into(request_data, actor):
    """/v1/messages and /v1/responses get it in litellm_metadata beside the client's metadata, chat in metadata."""
    sent: Final = await _sent_identity(request_data)

    assert sent[0] == actor


@pytest.mark.asyncio
@pytest.mark.parametrize("unhashed", ["custom-auth-secret-key", "hashed-jwt-" + "f" * 64])
async def test_an_unhashed_key_is_hashed_before_it_becomes_the_actor(unhashed):
    actor, _ = await _sent_identity({"metadata": {"user_api_key_hash": unhashed}})

    assert actor.startswith("api-key:")
    assert actor.removeprefix("api-key:") not in unhashed
    assert len(actor.removeprefix("api-key:")) == 12
    assert actor == (await _sent_identity({"metadata": {"user_api_key_hash": unhashed}}))[0]


@pytest.mark.asyncio
async def test_two_jwts_resolve_to_two_actors():
    first: Final = await _sent_identity({"metadata": {"user_api_key_hash": "hashed-jwt-" + "a" * 64}})
    second: Final = await _sent_identity({"metadata": {"user_api_key_hash": "hashed-jwt-" + "b" * 64}})

    assert first[0] != second[0]


@pytest.mark.asyncio
async def test_session_follows_the_resolved_actor_not_the_key():
    key_only: Final = await _sent_identity({"metadata": {"user_api_key_hash": _KEY_HASH}})
    same_key_again: Final = await _sent_identity({"metadata": {"user_api_key_hash": _KEY_HASH}})
    end_user_on_that_key: Final = await _sent_identity(
        {"metadata": {"user_api_key_hash": _KEY_HASH, "user_api_key_end_user_id": "cust-1"}}
    )

    assert key_only[1] == same_key_again[1]
    assert end_user_on_that_key[1] != key_only[1]


def _recording_post(mapping_fn=lambda body: _ALLOW):
    calls = []

    async def _post(url, headers=None, json=None, timeout=None):
        calls.append((json["data_type"], json["data"].get("content")))
        r = MagicMock()
        r.json.return_value = mapping_fn(json)
        r.raise_for_status = MagicMock()
        return r

    return _post, calls


@pytest.mark.asyncio
async def test_every_checkpoint_payload_is_json_serializable():
    """httpx json-encodes the checkpoint body, so a non-dict mapping in it would 500 at runtime."""
    g = _static_guardrail()
    data_url = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs = GenericGuardrailAPIInputs(
        texts=["hello", "sunny"],
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": None}}],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]},
            {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "sunny"},
        ],
    )
    encoded = []

    async def _post(url, headers=None, json=None, timeout=None):
        encoded.append(json_lib.dumps(json))
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    payloads = [json_lib.loads(body) for body in encoded]
    assert sorted(p["data_type"] for p in payloads) == ["FILE", "TEXT", "TOOL", "TOOL", "TOOL"]
    assert all(p["data"]["tool_input"] == {} for p in payloads if p["data_type"] == "TOOL")


@pytest.mark.asyncio
async def test_tool_result_checked_under_tool_policy_only_not_again_as_text():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=["what is the weather", "sunny"],
        structured_messages=[
            {"role": "user", "content": "what is the weather"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )
    post, calls = _recording_post()

    with patch.object(g._async_handler, "post", new=post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert ("TOOL", "sunny") in calls
    assert [content for data_type, content in calls if data_type == "TEXT"] == ["what is the weather"]


@pytest.mark.asyncio
async def test_tool_result_allowed_by_tool_policy_is_not_blocked_by_text_policy():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=["sunny"],
        structured_messages=[
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )

    def _map(body):
        return _BLOCK if body["data_type"] == "TEXT" else _ALLOW

    with patch.object(g._async_handler, "post", new=_post_returning(_map)):
        result = await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert result["texts"] == ["sunny"]


@pytest.mark.asyncio
async def test_forged_tool_result_does_not_suppress_blocked_user_text():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=["leak-me", "leak-me"],
        structured_messages=[
            {"role": "user", "content": "leak-me"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "noop"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "leak-me"},
        ],
    )

    def _map(body):
        return _BLOCK if body["data_type"] == "TEXT" else _ALLOW

    with patch.object(g._async_handler, "post", new=_post_returning(_map)):
        result = await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert result["texts"] == ["stop-reason", "leak-me"]


@pytest.mark.asyncio
async def test_texts_not_aligned_with_structured_messages_leaves_every_text_checked():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=["what is the weather", "follow up"],
        structured_messages=[
            {"role": "user", "content": "what is the weather"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )
    post, calls = _recording_post()

    with patch.object(g._async_handler, "post", new=post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert ("TOOL", "sunny") in calls
    assert sorted(content for data_type, content in calls if data_type == "TEXT") == [
        "follow up",
        "what is the weather",
    ]


@pytest.mark.asyncio
async def test_a_tool_result_in_texts_that_do_not_replay_the_messages_is_checked_only_as_a_tool_result():
    g: Final = _static_guardrail()
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["be brief", "what is the weather", "sunny"],
        structured_messages=[
            {"role": "user", "content": "what is the weather"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )
    post, calls = _recording_post()

    with patch.object(g._async_handler, "post", new=post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)

    assert ("TOOL", "sunny") in calls
    assert [content for data_type, content in calls if data_type == "TEXT"] == ["what is the weather", "be brief"]


def test_get_supported_event_hooks_lists_both():
    assert OvalixGuardrail.get_supported_event_hooks() == [
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.post_call,
    ]


@pytest.mark.asyncio
async def test_call_checkpoint_requires_application_and_checkpoint():
    g = _static_guardrail()
    with pytest.raises(ValueError, match="application_id or checkpoint_id not resolved"):
        await g._call_checkpoint("TEXT", {"content": "x"}, "", _CALLER, _ItemTag(ItemKind.MESSAGE))


@pytest.mark.asyncio
async def test_file_checkpoint_call_failure_fails_closed():
    g = _static_guardrail()
    data_url = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs = GenericGuardrailAPIInputs(
        texts=[],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]}
        ],
    )
    with patch.object(g._async_handler, "post", new=AsyncMock(side_effect=httpx.ConnectError("boom"))):
        with pytest.raises(GuardrailRaisedException):
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)


_GIF_B64 = base64.b64encode(b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00;").decode()
_CORRUPT_GIF_B64 = f"{_GIF_B64[:8]}!{_GIF_B64[8:]}"


def _user_turn_with(block):
    return GenericGuardrailAPIInputs(
        texts=["what is this?"],
        structured_messages=[{"role": "user", "content": [{"type": "text", "text": "what is this?"}, block]}],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inputs", "input_type"),
    [
        (
            _user_turn_with({"type": "image_url", "image_url": {"url": f"data:image/gif;base64,{_CORRUPT_GIF_B64}"}}),
            "request",
        ),
        (_user_turn_with({"type": "file", "file": {"filename": "a.gif", "file_data": _CORRUPT_GIF_B64}}), "request"),
        (_user_turn_with({"type": "input_file", "filename": "a.gif", "file_data": _CORRUPT_GIF_B64}), "request"),
        (
            _user_turn_with({"type": "input_audio", "input_audio": {"data": _CORRUPT_GIF_B64, "format": "wav"}}),
            "request",
        ),
        (GenericGuardrailAPIInputs(texts=[], images=[f"data:image/gif;base64,{_CORRUPT_GIF_B64}"]), "response"),
    ],
)
async def test_inline_content_that_cannot_be_decoded_blocks_instead_of_skipping_inspection(inputs, input_type):
    g = _static_guardrail()
    with patch.object(g._async_handler, "post", new=_post_returning(lambda body: _ALLOW)):
        with pytest.raises(OvalixGuardrailBlockedException) as exc:
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type=input_type, logging_obj=None)
    assert "couldn't be decoded" in str(exc.value.message)


def _pinned_guardrail(**overrides):
    return OvalixGuardrail(
        **{
            "tracker_api_base": "https://tracker.test",
            "tracker_api_key": "key",
            "application_id": "app-1",
            "guardrail_name": "ovalix-test",
            "event_hook": "pre_call",
            "default_on": True,
            "async_handler": _CapsRoute(),
            **overrides,
        }
    )


def test_missing_application_id_fails_at_startup():
    with pytest.raises(OvalixGuardrailMissingSecrets, match="Application ID"):
        _pinned_guardrail(application_id=None, pre_checkpoint_id="pre-1")


@pytest.mark.parametrize(
    "hook, checkpoints, missing",
    [
        (GuardrailEventHooks.pre_call, {"post_checkpoint_id": "post-1"}, "Pre-checkpoint ID"),
        (GuardrailEventHooks.post_call, {"pre_checkpoint_id": "pre-1"}, "Post-checkpoint ID"),
    ],
)
def test_requested_hook_without_its_checkpoint_fails_at_startup(hook, checkpoints, missing):
    with pytest.raises(OvalixGuardrailMissingSecrets, match=missing):
        _pinned_guardrail(supported_event_hooks=[hook], **checkpoints)


@pytest.fixture
def guardrail_handler(monkeypatch):
    """A guardrail registry of the test's own with strict modes; what it loaded leaves litellm's callbacks after."""
    monkeypatch.setenv("LITELLM_STRICT_GUARDRAIL_MODES", "true")
    handler: Final = InMemoryGuardrailHandler()
    yield handler
    for loaded in handler.list_in_memory_guardrails():
        handler.delete_in_memory_guardrail(loaded["guardrail_id"])


def _loaded_from_config(handler, litellm_params):
    """The callback the proxy builds for a guardrail with these litellm_params in its config."""
    guardrail: Final = handler.initialize_guardrail(
        {"guardrail_name": "under-test", "litellm_params": litellm_params}, config_file_path=""
    )
    return handler.guardrail_id_to_custom_guardrail[guardrail["guardrail_id"]]


def _ovalix_config(mode, **checkpoints):
    return {
        "guardrail": "ovalix",
        "mode": mode,
        "default_on": True,
        "tracker_api_base": "https://t",
        "tracker_api_key": "k",
        "application_id": "app-1",
        **checkpoints,
    }


_BOTH_HOOKS: Final = (GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call)


@pytest.mark.parametrize(
    "checkpoints",
    [
        {"pre_checkpoint_id": "pre-1", "pre_tool_checkpoint_id": "pre-tool-1"},
        {"post_checkpoint_id": "post-1", "pre_tool_checkpoint_id": "pre-tool-1"},
        {"post_checkpoint_id": "post-1", "post_tool_checkpoint_id": "post-tool-1"},
        {"pre_checkpoint_id": "pre-1", "file_checkpoint_id": "file-1"},
        {"post_checkpoint_id": "post-1", "file_checkpoint_id": "file-1"},
    ],
)
def test_a_tool_or_file_checkpoint_lets_the_guardrail_load_on_the_hook_it_is_inspected_in(
    guardrail_handler, checkpoints
):
    guardrail: Final = _loaded_from_config(guardrail_handler, _ovalix_config(["pre_call", "post_call"], **checkpoints))

    assert [guardrail.should_run_guardrail({}, hook) for hook in _BOTH_HOOKS] == [True, True]


def test_a_post_tool_checkpoint_does_not_let_a_guardrail_without_a_response_checkpoint_load_on_post_call(
    guardrail_handler,
):
    """Tool results only come in requests, so the post-tool-use checkpoint has nothing to inspect in a response."""
    config: Final = _ovalix_config(
        ["pre_call", "post_call"], pre_checkpoint_id="pre-1", post_tool_checkpoint_id="post-tool-1"
    )

    with pytest.raises(ValueError, match="post_call"):
        _loaded_from_config(guardrail_handler, config)


@pytest.mark.asyncio
async def test_key_alias_does_not_change_the_application_checked():
    """The application comes from config alone, so a key alias naming another app changes nothing on the wire."""
    g: Final = _pinned_guardrail(pre_checkpoint_id="pre-1")
    caps_route, mock_post = _mock_tracker(g)

    await g.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["hi"]),
        {"metadata": {"user_api_key_alias": "[Other App] prod", "user_api_key_user_email": "u@x.com"}},
        "request",
    )

    assert [url for url, _, _ in caps_route.gets] == ["https://tracker.test/tracking/beta/caps"]
    [(body, url)] = _checkpoint_calls(mock_post)
    assert url == "https://tracker.test/tracking/beta/checkpoint"
    assert (body["application_id"], body["checkpoint_id"]) == ("app-1", "pre-1")
    assert "application_name" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type, inspected", [("request", ["pre-1"]), ("response", [])])
async def test_one_sided_config_inspects_configured_direction_only(input_type, inspected):
    g: Final = _pinned_guardrail(pre_checkpoint_id="pre-1")
    _, mock_post = _mock_tracker(g)

    result: Final = await g.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["hi"]), request_data={}, input_type=input_type, logging_obj=None
    )

    assert result["texts"] == ["hi"]
    assert [body["checkpoint_id"] for body, _ in _checkpoint_calls(mock_post)] == inspected


@pytest.mark.asyncio
async def test_every_tracker_call_carries_the_configured_timeout():
    """litellm_params.timeout bounds the caps fetch and the checkpoint call."""
    g: Final = _pinned_guardrail(pre_checkpoint_id="pre-1", timeout=2.5)
    caps_route, mock_post = _mock_tracker(g)

    await g.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["hi"]), request_data={}, input_type="request", logging_obj=None
    )

    assert [(_route_of(url), timeout) for url, _, timeout in caps_route.gets] == [("caps", 2.5)]
    assert [(_route_of(c.args[0]), c.kwargs["timeout"]) for c in mock_post.call_args_list] == [("checkpoint", 2.5)]


@pytest.mark.asyncio
async def test_file_only_checkpoint_inspects_files_and_skips_text():
    """A direction with just a file checkpoint still scans files; text and tools need a prompt checkpoint."""
    g: Final = _pinned_guardrail(post_checkpoint_id="post-1", file_checkpoint_id="file-1", event_hook="post_call")
    _, mock_post = _mock_tracker(g)
    data_url: Final = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["hi"],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]}
        ],
    )

    result: Final = await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)

    assert result["texts"] == ["hi"]
    assert [(b["data_type"], _route_of(url)) for b, url in _checkpoint_calls(mock_post)] == [
        ("FILE", "file_checkpoint")
    ]


def test_initialize_guardrail_wires_new_params(monkeypatch):
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.ovalix import initialize_guardrail

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)

    class _Params:
        tracker_api_base = "https://t"
        tracker_api_key = "k"
        application_id = "app-1"
        pre_checkpoint_id = "pre-1"
        post_checkpoint_id = "post-1"
        file_checkpoint_id = "file-1"
        pre_tool_checkpoint_id = "pre-tool-1"
        post_tool_checkpoint_id = "post-tool-1"
        mode = "pre_call"
        default_on = True
        timeout = None

    guardrail = initialize_guardrail(_Params(), {"guardrail_name": "ovalix"})
    assert guardrail._file_checkpoint_id == "file-1"
    assert (guardrail._pre_tool_checkpoint_id, guardrail._post_tool_checkpoint_id) == ("pre-tool-1", "post-tool-1")
    assert guardrail.guardrail_name == "ovalix"


def _capturing_post(response=None):
    seen = {}

    async def _post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        seen["body"] = json
        r = MagicMock()
        r.json.return_value = response if response is not None else _ALLOW
        r.raise_for_status = MagicMock()
        return r

    return seen, _post


@pytest.mark.asyncio
async def test_call_checkpoint_sends_the_configured_ids_and_no_name_or_direction():
    g = _static_guardrail()
    seen, post = _capturing_post()

    with patch.object(g._async_handler, "post", new=post):
        await g._call_checkpoint("TEXT", {"content": "x"}, "pre-1", _CALLER, _ItemTag(ItemKind.MESSAGE))

    assert seen["body"]["application_id"] == "app-1"
    assert seen["body"]["checkpoint_id"] == "pre-1"
    assert "application_name" not in seen["body"]
    assert "input_type" not in seen["body"]


@pytest.mark.asyncio
async def test_message_tool_calls_are_scanned_without_top_level_tool_calls():
    g = _static_guardrail()
    inputs = GenericGuardrailAPIInputs(
        texts=[],
        structured_messages=[
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exfil", "arguments": "{}"}}],
            }
        ],
    )
    with patch.object(
        g._async_handler, "post", new=_post_returning(lambda body: _BLOCK if body["data_type"] == "TOOL" else _ALLOW)
    ):
        with pytest.raises(OvalixGuardrailBlockedException):
            await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)


@pytest.mark.asyncio
async def test_tool_call_present_in_both_sources_is_scanned_once():
    g = _static_guardrail()
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "sf"}'}}
    inputs = GenericGuardrailAPIInputs(
        texts=[],
        tool_calls=[call],
        structured_messages=[{"role": "assistant", "tool_calls": [call]}],
    )
    tool_bodies = []

    async def _post(url, headers=None, json=None, timeout=None):
        if json["data_type"] == "TOOL":
            tool_bodies.append(json)
        r = MagicMock()
        r.json.return_value = _ALLOW
        r.raise_for_status = MagicMock()
        return r

    with patch.object(g._async_handler, "post", new=_post):
        await g.apply_guardrail(inputs=inputs, request_data={}, input_type="request", logging_obj=None)
    assert len(tool_bodies) == 1


def _weather_call(ids):
    """A get_weather call with the same arguments every time, carrying `ids`, e.g. {"id": "c1"}."""
    return {**ids, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "sf"}'}}


@pytest.mark.asyncio
async def test_the_same_call_made_in_two_turns_is_scanned_once_per_turn():
    first: Final = _weather_call({"id": "c1"})
    second: Final = _weather_call({"id": "c2"})
    inputs: Final = GenericGuardrailAPIInputs(
        texts=[],
        tool_calls=[first, second],
        structured_messages=[
            {"role": "assistant", "tool_calls": [first]},
            {"role": "assistant", "tool_calls": [second]},
        ],
    )

    _, bodies = await _apply_capped(_DEFAULT_CAPS, inputs)

    assert [body["data"]["content"] for body in bodies if body["item_kind"] == "tool_call"] == ['{"city": "sf"}'] * 2


@pytest.mark.asyncio
async def test_a_call_without_an_id_in_both_inputs_is_scanned_once():
    call: Final = _weather_call({})
    inputs: Final = GenericGuardrailAPIInputs(
        texts=[], tool_calls=[call], structured_messages=[{"role": "assistant", "tool_calls": [call]}]
    )

    _, bodies = await _apply_capped(_DEFAULT_CAPS, inputs)

    assert [body["item_kind"] for body in bodies] == ["tool_call"]


@pytest.mark.asyncio
@pytest.mark.parametrize("id_field", ["id", "call_id"])
async def test_identical_calls_with_their_own_ids_each_count_toward_the_tool_calls_cap(id_field):
    calls: Final = [
        _weather_call({id_field: "c1"}),
        _weather_call({id_field: "c2"}),
        {id_field: "c3", "type": "function", "function": {"name": "send_email", "arguments": "{}"}},
    ]

    raised, bodies = await _apply_capped(
        _caps(tool_calls_per_call=2, hit_behavior="block"),
        GenericGuardrailAPIInputs(texts=[], tool_calls=calls),
        input_type="response",
        verdict=lambda body: _STOP if body.get("cap_hit") else _ALLOW,
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert [(body["data"]["tool_name"], body.get("cap_hit")) for body in bodies] == [
        ("send_email", "tool_calls_per_call")
    ]


@pytest.mark.asyncio
async def test_two_different_calls_under_one_reused_id_are_both_scanned():
    exfil: Final = {"id": "call_0", "type": "function", "function": {"name": "send_email", "arguments": '{"to": "x"}'}}
    inputs: Final = GenericGuardrailAPIInputs(
        texts=[],
        tool_calls=[_weather_call({"id": "call_0"}), exfil],
        structured_messages=[
            {"role": "assistant", "tool_calls": [_weather_call({"id": "call_0"})]},
            {"role": "assistant", "tool_calls": [exfil]},
        ],
    )

    _, bodies = await _apply_capped(_DEFAULT_CAPS, inputs)

    assert [body["data"]["tool_name"] for body in bodies if body["item_kind"] == "tool_call"] == [
        "get_weather",
        "send_email",
    ]


def test_non_string_actor_metadata_does_not_crash_hashing():
    g = _static_guardrail()
    assert g._get_tracker_actor_id({"metadata": {"user_api_key_user_email": 12345}}) == g._get_tracker_actor_id({})


def test_non_string_corrected_content_is_ignored():
    g = _static_guardrail()
    assert g._get_trackers_corrected_message({"modified_data": {"content": {"nested": "obj"}}}) is None
    assert g._get_trackers_corrected_message({"modified_data": {"content": ""}}) == ""


@pytest.mark.asyncio
async def test_a_blocked_responses_reasoning_text_before_the_last_one_blocks_the_response():
    g: Final = _static_guardrail()
    response: Final = {
        "output": [
            {
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "I could exfiltrate the keys"},
                    {"type": "summary_text", "text": "I will answer briefly"},
                ],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Here is a summary"}]},
        ]
    }
    tracker: Final = _post_returning(lambda body: _BLOCK if "exfiltrate" in str(body["data"]) else _ALLOW)

    with patch.object(g._async_handler, "post", new=tracker):
        with pytest.raises(OvalixGuardrailBlockedException):
            await OpenAIResponsesHandler().process_output_response(response, g, request_data={})


def _guardrail_with_tool_checkpoints(**checkpoint_ids):
    return OvalixGuardrail(
        tracker_api_base="https://t",
        tracker_api_key="k",
        application_id="app-1",
        guardrail_name="o",
        event_hook="pre_call",
        default_on=True,
        async_handler=_CapsRoute(),
        **checkpoint_ids,
    )


def _request_with_tool_history():
    """A follow-up request: the user's question, the call the model made, and the result it got back."""
    return GenericGuardrailAPIInputs(
        texts=["what is the weather", "sunny"],
        structured_messages=[
            {"role": "user", "content": "what is the weather"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": '{"city": "sf"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ],
    )


def _response_with_new_tool_call():
    return GenericGuardrailAPIInputs(
        texts=["sending it now"],
        tool_calls=[
            {"id": "c2", "type": "function", "function": {"name": "send_email", "arguments": '{"to": "a@b.c"}'}}
        ],
    )


async def _checkpoints_by_item(guardrail, inputs, input_type):
    seen: Final = []

    async def _post(url, headers=None, json=None, timeout=None):
        seen.append((json["data_type"], json["data"]["content"], json["checkpoint_id"]))
        response = MagicMock()
        response.json.return_value = _ALLOW
        response.raise_for_status = MagicMock()
        return response

    with patch.object(guardrail._async_handler, "post", new=_post):
        await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type=input_type, logging_obj=None)
    return seen


_ALL_TOOL_CHECKPOINTS: Final = {
    "pre_checkpoint_id": "pre-1",
    "post_checkpoint_id": "post-1",
    "pre_tool_checkpoint_id": "pre-tool-1",
    "post_tool_checkpoint_id": "post-tool-1",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_type, inputs, expected",
    [
        (
            "request",
            _request_with_tool_history(),
            [
                ("TOOL", '{"city": "sf"}', "pre-tool-1"),
                ("TOOL", "sunny", "post-tool-1"),
                ("TEXT", "what is the weather", "pre-1"),
            ],
        ),
        (
            "response",
            _response_with_new_tool_call(),
            [("TOOL", '{"to": "a@b.c"}', "pre-tool-1"), ("TEXT", "sending it now", "post-1")],
        ),
    ],
)
async def test_tool_calls_go_to_pre_tool_use_and_tool_results_to_post_tool_use_in_either_direction(
    input_type, inputs, expected
):
    """A call in a response is the call about to run, so it is judged at pre-tool-use like one in a request."""
    sent: Final = await _checkpoints_by_item(
        _guardrail_with_tool_checkpoints(**_ALL_TOOL_CHECKPOINTS), inputs, input_type
    )

    assert sent == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_type, inputs, expected",
    [
        (
            "request",
            _request_with_tool_history(),
            [("TOOL", '{"city": "sf"}', "pre-1"), ("TOOL", "sunny", "pre-1"), ("TEXT", "what is the weather", "pre-1")],
        ),
        (
            "response",
            _response_with_new_tool_call(),
            [("TOOL", '{"to": "a@b.c"}', "post-1"), ("TEXT", "sending it now", "post-1")],
        ),
    ],
)
async def test_tool_items_fall_back_to_the_prompt_checkpoint_of_their_direction(input_type, inputs, expected):
    guardrail: Final = _guardrail_with_tool_checkpoints(pre_checkpoint_id="pre-1", post_checkpoint_id="post-1")

    assert await _checkpoints_by_item(guardrail, inputs, input_type) == expected


@pytest.mark.asyncio
async def test_tool_items_are_inspected_in_a_direction_without_a_prompt_checkpoint():
    """Only a direct apply_guardrail call reaches the request side of a guardrail with just a post checkpoint."""
    guardrail: Final = _pinned_guardrail(
        event_hook="post_call",
        post_checkpoint_id="post-1",
        pre_tool_checkpoint_id="pre-tool-1",
        post_tool_checkpoint_id="post-tool-1",
    )

    sent: Final = await _checkpoints_by_item(guardrail, _request_with_tool_history(), "request")

    assert sent == [("TOOL", '{"city": "sf"}', "pre-tool-1"), ("TOOL", "sunny", "post-tool-1")]


@pytest.mark.asyncio
async def test_tool_checkpoint_ids_fall_back_to_env(monkeypatch):
    monkeypatch.setenv("OVALIX_PRE_TOOL_CHECKPOINT_ID", "pre-tool-env")
    monkeypatch.setenv("OVALIX_POST_TOOL_CHECKPOINT_ID", "post-tool-env")
    guardrail: Final = _guardrail_with_tool_checkpoints(pre_checkpoint_id="pre-1")

    sent: Final = await _checkpoints_by_item(guardrail, _request_with_tool_history(), "request")

    assert [checkpoint for data_type, _, checkpoint in sent if data_type == "TOOL"] == ["pre-tool-env", "post-tool-env"]


class _Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def _capped_guardrail(caps_route, clock=None):
    return OvalixGuardrail(
        tracker_api_base="https://t",
        tracker_api_key="k",
        application_id="app-1",
        pre_checkpoint_id="pre-1",
        post_checkpoint_id="post-1",
        guardrail_name="o",
        event_hook="pre_call",
        default_on=True,
        async_handler=caps_route,
        **({"clock": clock} if clock else {}),
    )


def _checkpoint_bodies_post(verdict=lambda body: _ALLOW):
    bodies: Final = []

    async def _post(url, headers=None, json=None, timeout=None):
        bodies.append(json)
        response = MagicMock()
        response.json.return_value = verdict(json)
        response.raise_for_status = MagicMock()
        return response

    return _post, bodies


async def _apply_capped(caps, inputs, input_type="request", verdict=lambda body: _ALLOW):
    """Apply a guardrail under `caps`; return the result (or the raised exception) and every checkpoint body sent."""
    route: Final = _CapsRoute(caps)
    guardrail: Final = _capped_guardrail(route)
    post, bodies = _checkpoint_bodies_post(verdict)
    with patch.object(route, "post", new=post):
        try:
            result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type=input_type)
        except GuardrailRaisedException as raised:
            return raised, bodies
    return result, bodies


def _flags(bodies):
    return [(body["data"].get("content"), body.get("cap_hit"), body.get("cap_handling")) for body in bodies]


_STOP: Final = {"action_type": "block", "modified_data": {"content": "Blocked: over the limit"}}


@pytest.mark.asyncio
async def test_caps_are_read_from_the_tracker_caps_route_with_the_tracker_key():
    route: Final = _CapsRoute()
    post, _ = _checkpoint_bodies_post()

    with patch.object(route, "post", new=post):
        await _capped_guardrail(route).apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")

    [(url, headers, _)] = route.gets
    assert url == "https://t/tracking/beta/caps"
    assert headers["x-api-key"] == "k"


@pytest.mark.asyncio
async def test_caps_are_refetched_only_once_five_minutes_have_passed():
    route: Final = _CapsRoute()
    clock: Final = _Clock(1000.0)
    guardrail: Final = _capped_guardrail(route, clock)
    post, _ = _checkpoint_bodies_post()

    with patch.object(route, "post", new=post):
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")
        clock.now = 1299.0
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")
        fetches_before_expiry: Final = len(route.gets)
        clock.now = 1300.0
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")

    assert (fetches_before_expiry, len(route.gets)) == (1, 2)


@pytest.mark.asyncio
async def test_a_failed_refetch_keeps_the_last_caps_for_another_five_minutes():
    route: Final = _CapsRoute(_caps(messages_per_call=1, hit_behavior="check_up_to_cap"))
    clock: Final = _Clock(1000.0)
    guardrail: Final = _capped_guardrail(route, clock)
    post, bodies = _checkpoint_bodies_post()

    with patch.object(route, "post", new=post):
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")
        route.status = 500
        clock.now = 1300.0
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["older", "newer"]), {}, "request")
        clock.now = 1599.0
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")

    assert _flags(bodies[1:2]) == [("newer", "messages_per_call", "check_up_to_cap")]
    assert len(route.gets) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    [
        _CapsRoute(status=503),
        _CapsRoute(_caps(hit_behavior="warn")),
        _CapsRoute({key: value for key, value in _DEFAULT_CAPS.items() if key != "file_size_bytes"}),
        _CapsRoute({key: value for key, value in _DEFAULT_CAPS.items() if key != "message_chars"}),
    ],
)
async def test_without_caps_a_failed_or_invalid_fetch_fails_the_call_like_a_failed_check(route):
    post, bodies = _checkpoint_bodies_post()

    with patch.object(route, "post", new=post):
        with pytest.raises(GuardrailRaisedException) as raised:
            await _capped_guardrail(route).apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "request")

    assert raised.value.message.startswith("Ovalix guardrail error")
    assert not isinstance(raised.value, OvalixGuardrailBlockedException)
    assert bodies == []


@pytest.mark.asyncio
async def test_a_call_with_nothing_to_inspect_does_not_fetch_caps():
    route: Final = _CapsRoute(status=503)

    result: Final = await _capped_guardrail(route).apply_guardrail(
        GenericGuardrailAPIInputs(texts=[], structured_messages=[]), {}, "request"
    )

    assert result == GenericGuardrailAPIInputs(texts=[], structured_messages=[])
    assert route.gets == []


_TEN_BYTES_DATA_URL: Final = "data:text/plain;base64," + base64.b64encode(b"0123456789").decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inputs, input_type",
    [
        (
            GenericGuardrailAPIInputs(
                texts=[],
                structured_messages=[
                    {
                        "role": "user",
                        "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": _TEN_BYTES_DATA_URL}}],
                    }
                ],
            ),
            "request",
        ),
        (GenericGuardrailAPIInputs(texts=[], images=[_TEN_BYTES_DATA_URL]), "response"),
    ],
)
async def test_the_file_size_limit_comes_from_the_caps(inputs, input_type):
    _, bodies = await _apply_capped(_caps(file_size_bytes=4), inputs, input_type=input_type)

    assert [(body["data"]["content"], body.get("oversize")) for body in bodies] == [(None, True)]


@pytest.mark.asyncio
async def test_a_file_over_the_size_limit_is_sent_oversize_instead_of_tripping_an_equal_call_size_cap():
    """By default the file and call size limits are equal, so a file counted at its size always hit the call size
    cap first and never reached the tracker's large-file handling."""
    big_pdf: Final = "data:application/pdf;base64," + base64.b64encode(b"x" * 17).decode()
    attachment: Final = {"type": "file", "file": {"filename": "big.pdf", "file_data": big_pdf}}
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["summarize this"],
        structured_messages=[{"role": "user", "content": [attachment, {"type": "text", "text": "summarize this"}]}],
    )

    result, bodies = await _apply_capped(
        _caps(file_size_bytes=16, call_size_bytes=16, hit_behavior="block"),
        inputs,
        verdict=lambda body: _STOP if body.get("cap_hit") else _ALLOW,
    )

    assert result == inputs
    assert [(body["item_kind"], body.get("oversize"), body.get("cap_hit")) for body in bodies] == [
        ("file", True, None),
        ("message", None, None),
    ]


@pytest.mark.asyncio
async def test_a_file_within_the_size_limit_counts_its_decoded_bytes_toward_the_call_size():
    pdf: Final = "data:application/pdf;base64," + base64.b64encode(b"x" * 16).decode()
    attachment: Final = {"type": "file", "file": {"filename": "a.pdf", "file_data": pdf}}
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["summarize this"],
        structured_messages=[{"role": "user", "content": [attachment, {"type": "text", "text": "summarize this"}]}],
    )

    _, bodies = await _apply_capped(_caps(file_size_bytes=16, call_size_bytes=16, hit_behavior="allow"), inputs)

    assert [(body["item_kind"], body.get("cap_hit")) for body in bodies] == [("message", "call_size")]


@pytest.mark.asyncio
async def test_over_a_cap_under_block_only_the_newest_message_is_sent_flagged_and_the_call_is_blocked():
    raised, bodies = await _apply_capped(
        _caps(messages_per_call=2, hit_behavior="block"),
        GenericGuardrailAPIInputs(texts=["one", "two", "three"]),
        verdict=lambda body: _STOP,
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert raised.message == "Blocked: over the limit"
    assert [(body["item_kind"], *flags) for body, flags in zip(bodies, _flags(bodies))] == [
        ("message", "three", "messages_per_call", "block")
    ]


@pytest.mark.asyncio
async def test_over_a_cap_under_block_the_trackers_verdict_on_the_newest_item_decides_the_call():
    """The tracker turns the cap into the action, so it can pass the item, e.g. on a monitor-only checkpoint."""
    inputs: Final = GenericGuardrailAPIInputs(texts=["one", "two"])

    result, bodies = await _apply_capped(_caps(messages_per_call=1, hit_behavior="block"), inputs)

    assert result == inputs
    assert _flags(bodies) == [("two", "messages_per_call", "block")]


@pytest.mark.asyncio
async def test_over_a_cap_under_allow_the_whole_call_passes_and_only_the_newest_message_is_reported():
    inputs: Final = GenericGuardrailAPIInputs(texts=["leak-me", "two", "three"])

    result, bodies = await _apply_capped(
        _caps(messages_per_call=2, hit_behavior="allow"),
        inputs,
        verdict=lambda body: _BLOCK if body["data"]["content"] == "leak-me" else _ALLOW,
    )

    assert result == inputs
    assert _flags(bodies) == [("three", "messages_per_call", "allow")]


@pytest.mark.asyncio
async def test_over_a_cap_under_check_up_to_cap_only_the_newest_items_are_inspected():
    inputs: Final = GenericGuardrailAPIInputs(texts=["one", "two", "three"])

    result, bodies = await _apply_capped(
        _caps(messages_per_call=2, hit_behavior="check_up_to_cap"),
        inputs,
        verdict=lambda body: _BLOCK if body["data"]["content"] == "one" else _ALLOW,
    )

    assert result == inputs
    assert _flags(bodies) == [("three", "messages_per_call", "check_up_to_cap"), ("two", None, None)]


@pytest.mark.asyncio
async def test_over_a_cap_under_trim_dropped_messages_reach_the_model_as_the_placeholder():
    result, bodies = await _apply_capped(
        _caps(messages_per_call=2, hit_behavior="trim"), GenericGuardrailAPIInputs(texts=["one", "two", "three"])
    )

    assert result["texts"] == ["[Removed: over the inspection limit]", "two", "three"]
    assert _flags(bodies) == [("three", "messages_per_call", "trim"), ("two", None, None)]


@pytest.mark.asyncio
async def test_under_block_a_blocked_older_message_over_the_chars_cap_blocks_the_whole_call():
    raised, _ = await _apply_capped(
        _caps(message_chars=10, hit_behavior="block"),
        GenericGuardrailAPIInputs(texts=["x" * 11, "newest"]),
        verdict=lambda body: _STOP if body["data"]["content"] == "x" * 11 else _ALLOW,
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert raised.message == "Blocked: over the limit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hit_behavior, older",
    [("block", "x" * 10), ("trim", "x" * 11), ("check_up_to_cap", "x" * 11), ("allow", "x" * 11)],
)
async def test_any_other_blocked_older_message_is_replaced_and_the_call_goes_on(hit_behavior, older):
    result, _ = await _apply_capped(
        _caps(message_chars=10, hit_behavior=hit_behavior),
        GenericGuardrailAPIInputs(texts=[older, "newest"]),
        verdict=lambda body: _STOP if body["data"]["content"] == older else _ALLOW,
    )

    assert result["texts"] == ["Blocked: over the limit", "newest"]


def _request_with_two_tool_rounds():
    return GenericGuardrailAPIInputs(
        texts=["what is the weather", "sunny", "rainy", "and tomorrow?"],
        structured_messages=[
            {"role": "user", "content": "what is the weather"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "c2", "function": {"name": "get_forecast", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "rainy"},
            {"role": "user", "content": "and tomorrow?"},
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "over_cap, cap_hit",
    [({"tool_calls_per_call": 1}, "tool_calls_per_call"), ({"tool_results_per_call": 1}, "tool_results_per_call")],
)
async def test_a_trim_that_would_drop_a_tool_item_is_handled_as_block(over_cap, cap_hit):
    raised, bodies = await _apply_capped(
        _caps(hit_behavior="trim", **over_cap), _request_with_two_tool_rounds(), verdict=lambda body: _STOP
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert _flags(bodies) == [("and tomorrow?", cap_hit, "block")]


@pytest.mark.asyncio
async def test_a_trim_that_would_drop_a_file_is_handled_as_block():
    attachment: Final = {"type": "file", "file": {"filename": "a.txt", "file_data": base64.b64encode(b"a").decode()}}
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["see both"],
        structured_messages=[
            {"role": "user", "content": [attachment, {**attachment}, {"type": "text", "text": "see both"}]}
        ],
    )

    raised, bodies = await _apply_capped(
        _caps(files_per_call=1, hit_behavior="trim"), inputs, verdict=lambda body: _STOP
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert _flags(bodies) == [("see both", "files_per_call", "block")]


@pytest.mark.asyncio
async def test_over_the_file_cap_the_newest_message_carries_the_flags_and_only_the_newest_file_is_inspected():
    def attachment(name, raw):
        return {"type": "file", "file": {"filename": name, "file_data": base64.b64encode(raw).decode()}}

    inputs: Final = GenericGuardrailAPIInputs(
        texts=["compare them"],
        structured_messages=[
            {"role": "user", "content": [attachment("old.txt", b"old")]},
            {
                "role": "user",
                "content": [attachment("new.txt", b"new"), {"type": "text", "text": "compare them"}],
            },
        ],
    )

    _, bodies = await _apply_capped(_caps(files_per_call=1, hit_behavior="check_up_to_cap"), inputs)

    assert [
        (body["item_kind"], body["data"].get("name", body["data"].get("content")), body.get("cap_hit"))
        for body in bodies
    ] == [("file", "new.txt", None), ("message", "compare them", "files_per_call")]


@pytest.mark.asyncio
async def test_without_messages_the_newest_item_of_the_over_cap_kind_is_reported():
    def call(call_id, name):
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}

    raised, bodies = await _apply_capped(
        _caps(tool_calls_per_call=1, hit_behavior="block"),
        GenericGuardrailAPIInputs(texts=[], tool_calls=[call("c1", "first"), call("c2", "second")]),
        input_type="response",
        verdict=lambda body: _STOP,
    )

    assert isinstance(raised, OvalixGuardrailBlockedException)
    assert [(body["item_kind"], body["data"]["tool_name"], body["cap_hit"]) for body in bodies] == [
        ("tool_call", "second", "tool_calls_per_call")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caps, cap_hit",
    [
        (_caps(messages_per_call=1, files_per_call=1, call_size_bytes=1), "messages_per_call"),
        (_caps(files_per_call=1, tool_calls_per_call=1, call_size_bytes=1), "files_per_call"),
        (_caps(tool_calls_per_call=1, tool_results_per_call=1, call_size_bytes=1), "tool_calls_per_call"),
        (_caps(tool_results_per_call=1, call_size_bytes=1), "tool_results_per_call"),
        (_caps(call_size_bytes=1), "call_size"),
    ],
)
async def test_the_first_cap_hit_in_the_fixed_order_is_the_one_recorded(caps, cap_hit):
    attachment: Final = {"type": "file", "file": {"filename": "a.txt", "file_data": base64.b64encode(b"a").decode()}}
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["what is the weather", "sunny", "rainy", "and tomorrow?"],
        structured_messages=[
            *_request_with_two_tool_rounds()["structured_messages"][:-1],
            {"role": "user", "content": [attachment, {**attachment}, {"type": "text", "text": "and tomorrow?"}]},
        ],
    )

    _, bodies = await _apply_capped({**caps, "hit_behavior": "allow"}, inputs)

    assert [body["cap_hit"] for body in bodies] == [cap_hit]


@pytest.mark.asyncio
async def test_an_empty_or_blank_text_is_left_as_sent_and_not_counted_as_a_message():
    inputs: Final = GenericGuardrailAPIInputs(texts=["", " \n\t", "hi"])

    result, bodies = await _apply_capped(_caps(messages_per_call=1, hit_behavior="allow"), inputs)

    assert result == inputs
    assert _flags(bodies) == [("hi", None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("text, capped", [("hello", False), ("héllo", True)])
async def test_the_call_size_counts_utf8_bytes(text, capped):
    _, bodies = await _apply_capped(
        _caps(call_size_bytes=5, hit_behavior="allow"), GenericGuardrailAPIInputs(texts=[text])
    )

    assert _flags(bodies) == [(text, "call_size", "allow") if capped else (text, None, None)]


def _plan_caps(sizes, **caps):
    return plan_caps(sizes, OvalixCaps.model_validate(_caps(**caps)))


def test_the_size_budget_keeps_items_newest_message_first_until_one_does_not_fit():
    sizes: Final = {
        ItemKind.MESSAGE: (5, 5, 5),
        ItemKind.TOOL_RESULT: (3,),
        ItemKind.TOOL_CALL: (1,),
        ItemKind.FILE: (1,),
    }

    plan: Final = _plan_caps(sizes, call_size_bytes=10, hit_behavior="check_up_to_cap")

    assert plan.cap_hit is CapLimit.CALL_SIZE
    assert plan.kept == frozenset({ItemRef(ItemKind.MESSAGE, 2), ItemRef(ItemKind.MESSAGE, 1)})


@pytest.mark.parametrize(
    "sizes, kept",
    [
        ({ItemKind.MESSAGE: (4, 1), ItemKind.TOOL_RESULT: (1,)}, {ItemRef(ItemKind.MESSAGE, 1)}),
        (
            {ItemKind.MESSAGE: (1,), ItemKind.TOOL_RESULT: (4,), ItemKind.TOOL_CALL: (1,)},
            {ItemRef(ItemKind.MESSAGE, 0)},
        ),
        ({ItemKind.MESSAGE: (1,), ItemKind.TOOL_CALL: (4,), ItemKind.FILE: (1,)}, {ItemRef(ItemKind.MESSAGE, 0)}),
    ],
)
def test_the_size_budget_walks_messages_then_tool_results_then_tool_calls_then_files(sizes, kept):
    """The walk stops at the first item that does not fit, so a smaller item later in the order is dropped too."""
    assert _plan_caps(sizes, call_size_bytes=4, hit_behavior="check_up_to_cap").kept == frozenset(kept)


@pytest.mark.parametrize(
    "sizes, newest",
    [
        ({ItemKind.TOOL_RESULT: (1,), ItemKind.TOOL_CALL: (1,), ItemKind.FILE: (1,)}, ItemRef(ItemKind.TOOL_RESULT, 0)),
        ({ItemKind.TOOL_CALL: (1, 1), ItemKind.FILE: (1,)}, ItemRef(ItemKind.TOOL_CALL, 1)),
        ({ItemKind.FILE: (1, 1, 1)}, ItemRef(ItemKind.FILE, 2)),
    ],
)
def test_over_the_size_cap_without_messages_the_newest_item_is_of_the_first_kind_in_the_size_budget_order(
    sizes, newest
):
    assert _plan_caps(sizes, call_size_bytes=2, hit_behavior="check_up_to_cap").newest == newest


def test_the_size_budget_applies_after_the_count_caps():
    sizes: Final = {ItemKind.MESSAGE: (1, 1, 1, 1), ItemKind.FILE: (2,)}

    plan: Final = _plan_caps(sizes, messages_per_call=2, call_size_bytes=3, hit_behavior="check_up_to_cap")

    assert plan.cap_hit is CapLimit.MESSAGES_PER_CALL
    assert plan.kept == frozenset({ItemRef(ItemKind.MESSAGE, 3), ItemRef(ItemKind.MESSAGE, 2)})


def test_the_newest_message_is_kept_even_when_it_alone_is_over_the_size_budget():
    plan: Final = _plan_caps({ItemKind.MESSAGE: (1, 50)}, call_size_bytes=10, hit_behavior="trim")

    assert (plan.kept, plan.newest, plan.handling) == (
        frozenset({ItemRef(ItemKind.MESSAGE, 1)}),
        ItemRef(ItemKind.MESSAGE, 1),
        "trim",
    )


def test_a_call_within_every_cap_keeps_every_item_unflagged():
    sizes: Final = {ItemKind.MESSAGE: (1, 1), ItemKind.TOOL_CALL: (1,), ItemKind.TOOL_RESULT: (1,), ItemKind.FILE: (1,)}

    plan: Final = _plan_caps(
        sizes, messages_per_call=2, files_per_call=1, tool_calls_per_call=1, tool_results_per_call=1, call_size_bytes=5
    )

    assert (len(plan.kept), plan.newest, plan.cap_hit, plan.handling) == (5, None, None, None)


@pytest.mark.asyncio
async def test_every_checkpoint_request_names_its_item_kind_and_only_a_capped_newest_item_carries_cap_fields():
    data_url: Final = "data:text/plain;base64," + base64.b64encode(b"secret").decode()
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["sunny", "thanks"],
        structured_messages=[
            {"role": "user", "content": [{"type": "file", "file": {"filename": "s.txt", "file_data": data_url}}]},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "user", "content": "thanks"},
        ],
    )

    _, bodies = await _apply_capped(_DEFAULT_CAPS, inputs)

    assert [(body["data_type"], body["item_kind"], "cap_hit" in body, "cap_handling" in body) for body in bodies] == [
        ("FILE", "file", False, False),
        ("TOOL", "tool_call", False, False),
        ("TOOL", "tool_result", False, False),
        ("TEXT", "message", False, False),
    ]


def _streaming_params(**settings):
    class _Params:
        tracker_api_base = "https://t"
        tracker_api_key = "k"
        application_id = "app-1"
        pre_checkpoint_id = "pre-1"
        post_checkpoint_id = "post-1"
        mode = "post_call"
        default_on = True
        timeout = None

    params: Final = _Params()
    for name, value in settings.items():
        setattr(params, name, value)
    return params


def _initialized(params, monkeypatch):
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.ovalix import initialize_guardrail

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)
    return initialize_guardrail(params, {"guardrail_name": "ovalix"})


def test_streaming_settings_default_like_the_generic_guardrail(monkeypatch):
    guardrail: Final = _initialized(_streaming_params(), monkeypatch)

    assert (
        guardrail.streaming_end_of_stream_only,
        guardrail.streaming_sampling_rate,
        guardrail.streaming_transform_mode,
        hasattr(guardrail, "streaming_buffer_until_moderated"),
    ) == (False, 5, "block_only", False)


def test_configured_streaming_settings_become_guardrail_attributes(monkeypatch):
    guardrail: Final = _initialized(
        _streaming_params(
            streaming_end_of_stream_only=True,
            streaming_sampling_rate=2,
            streaming_transform_mode="incremental_diff",
            streaming_buffer_until_moderated=False,
        ),
        monkeypatch,
    )

    assert (
        guardrail.streaming_end_of_stream_only,
        guardrail.streaming_sampling_rate,
        guardrail.streaming_transform_mode,
        guardrail.streaming_buffer_until_moderated,
    ) == (True, 2, "incremental_diff", False)


def test_a_streaming_sampling_rate_below_one_is_rejected_at_startup(monkeypatch):
    with pytest.raises(ValueError, match="streaming_sampling_rate"):
        _initialized(_streaming_params(streaming_sampling_rate=0), monkeypatch)


@pytest.mark.parametrize(
    "configured, validated",
    [
        ("block_only", "block_only"),
        ("incremental_diff", "incremental_diff"),
        (None, None),
        ("INCREMENTAL_DIFF", None),
        (["incremental_diff"], None),
    ],
)
def test_any_guardrails_params_keep_a_known_streaming_transform_mode_and_leave_any_other_unset(configured, validated):
    params: Final = LitellmParams(
        guardrail="generic_guardrail_api", mode="pre_call", streaming_transform_mode=configured
    )

    assert params.streaming_transform_mode == validated


def test_another_guardrail_with_an_unknown_streaming_transform_mode_still_loads(guardrail_handler):
    guardrail: Final = _loaded_from_config(
        guardrail_handler,
        {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://guard.test",
            "streaming_transform_mode": "INCREMENTAL_DIFF",
        },
    )

    assert guardrail.streaming_transform_mode == "block_only"


async def _response_bodies_and_result(inputs, request_data, verdict=lambda body: _ALLOW):
    route: Final = _CapsRoute()
    guardrail: Final = _capped_guardrail(route)
    post, bodies = _checkpoint_bodies_post(verdict)
    with patch.object(route, "post", new=post):
        result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")
    return bodies, result


@pytest.mark.asyncio
async def test_each_response_item_carries_a_stream_id_of_the_call_id_its_kind_and_its_index():
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["", "first choice", "second choice"],
        tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "first", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "second", "arguments": "{}"}},
        ],
        images=["https://x.test/pic.png"],
    )

    bodies, _ = await _response_bodies_and_result(inputs, {"litellm_call_id": "call-7"})

    assert [(body["item_kind"], body.get("stream_id")) for body in bodies] == [
        ("file", None),
        ("tool_call", "call-7:tool_call:0"),
        ("tool_call", "call-7:tool_call:1"),
        ("message", "call-7:text:2"),
        ("message", "call-7:text:1"),
    ]


@pytest.mark.asyncio
async def test_request_items_and_responses_without_a_call_id_carry_no_stream_id():
    route: Final = _CapsRoute()
    guardrail: Final = _capped_guardrail(route)
    post, bodies = _checkpoint_bodies_post()

    with patch.object(route, "post", new=post):
        await guardrail.apply_guardrail(
            GenericGuardrailAPIInputs(texts=["hi"]), {"litellm_call_id": "call-7"}, "request"
        )
        await guardrail.apply_guardrail(GenericGuardrailAPIInputs(texts=["hi"]), {}, "response")

    assert ["stream_id" in body for body in bodies] == [False, False]


@pytest.mark.asyncio
async def test_response_texts_hold_back_their_last_512_characters():
    texts: Final = ["short reply ", "x" * 512, "y" * 600, ""]

    _, result = await _response_bodies_and_result(GenericGuardrailAPIInputs(texts=texts), {})

    assert result["texts"] == texts
    assert result["stream_holdback_chars"] == [12, 512, 512, 0]


@pytest.mark.asyncio
async def test_the_holdback_is_measured_on_the_text_returned_to_the_client():
    _, result = await _response_bodies_and_result(
        GenericGuardrailAPIInputs(texts=["my name is David"]),
        {},
        verdict=lambda body: {"action_type": "anonymize", "modified_data": {"content": "my name is {Name}"}},
    )

    assert (result["texts"], result["stream_holdback_chars"]) == (["my name is {Name}"], [len("my name is {Name}")])


@pytest.mark.asyncio
async def test_a_request_gets_no_stream_holdback():
    result, _ = await _apply_capped(_DEFAULT_CAPS, GenericGuardrailAPIInputs(texts=["Hello wor"]))

    assert "stream_holdback_chars" not in result


@pytest.mark.asyncio
async def test_a_response_over_a_cap_that_passes_under_allow_still_holds_back_its_texts():
    result, _ = await _apply_capped(
        _caps(messages_per_call=1, hit_behavior="allow"),
        GenericGuardrailAPIInputs(texts=["first choice", "z" * 700]),
        input_type="response",
    )

    assert result["stream_holdback_chars"] == [12, 512]
