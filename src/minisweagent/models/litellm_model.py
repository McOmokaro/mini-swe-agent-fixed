import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import litellm
from pydantic import BaseModel

from minisweagent.exceptions import FormatError
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from minisweagent.models.utils.anthropic_utils import _reorder_anthropic_thinking_blocks
from minisweagent.models.utils.cache_control import set_cache_control
from minisweagent.models.utils.openai_multimodal import expand_multimodal_content
from minisweagent.models.utils.retry import retry

logger = logging.getLogger("litellm_model")


class LitellmModelConfig(BaseModel):
    model_name: str
    """Model name. Highly recommended to include the provider in the model name, e.g., `anthropic/claude-sonnet-4-5-20250929`."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    litellm_model_registry: Path | str | None = os.getenv("LITELLM_MODEL_REGISTRY_PATH")
    """Model registry for cost tracking and model metadata. See the local model guide (https://mini-swe-agent.com/latest/models/local_models/) for more details."""
    context_window: int | None = None
    """Max input tokens (used for context management). Looked up in LiteLLM's model registry if not set."""
    set_cache_control: Literal["default_end"] | None = None
    """Set explicit cache control markers, for example for Anthropic models"""
    cost_tracking: Literal["default", "ignore_errors", "error"] = os.getenv("MSWEA_COST_TRACKING", "default")
    """Cost tracking mode: "default" (warn and continue when cost can't be computed — fork change),
    "ignore_errors" (silently continue), or "error" (raise)."""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    multimodal_regex: str = ""
    """Regex to extract multimodal content. Empty string disables multimodal processing."""


class LitellmModel:
    abort_exceptions: list[type[Exception]] = [
        litellm.exceptions.UnsupportedParamsError,
        litellm.exceptions.NotFoundError,
        litellm.exceptions.PermissionDeniedError,
        litellm.exceptions.ContextWindowExceededError,
        litellm.exceptions.AuthenticationError,
        KeyboardInterrupt,
    ]
    query_text_kwargs: dict[str, Any] = {"tool_choice": "none"}
    """Extra API arguments for `query_text`. Tools stay declared (needed for tool call history), but cannot be called."""

    def __init__(self, *, config_class: Callable = LitellmModelConfig, **kwargs):
        self.config = config_class(**kwargs)
        if self.config.litellm_model_registry and Path(self.config.litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(self.config.litellm_model_registry).read_text()))

    @property
    def context_window(self) -> int:
        """Max input tokens: `config.context_window`, else LiteLLM's model registry,
        else `MSWEA_CONTEXT_WINDOW`, else a safe default (with a warning).

        Fork change: an unknown model no longer raises here — the upstream behavior
        killed every run at step 1 for models absent from LiteLLM's registry
        (e.g. custom OpenAI-compatible endpoints). `config.context_window` still wins.
        """
        if self.config.context_window:
            return self.config.context_window
        try:
            return int(litellm.get_model_info(self.config.model_name)["max_input_tokens"])
        except Exception:
            pass
        env_value = os.getenv("MSWEA_CONTEXT_WINDOW")
        if env_value:
            try:
                return int(env_value)
            except ValueError:
                logger.warning("Ignoring non-integer MSWEA_CONTEXT_WINDOW=%r", env_value)
        default = 128000
        logger.warning(
            "Could not look up a context window for %r in LiteLLM's registry; defaulting to "
            "%d tokens. Set `model.context_window` or `MSWEA_CONTEXT_WINDOW` to override.",
            self.config.model_name,
            default,
        )
        return default

    def _query(self, messages: list[dict[str, str]], **kwargs):
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=[BASH_TOOL],
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = [{k: v for k, v in msg.items() if k != "extra"} for msg in messages]
        prepared = _reorder_anthropic_thinking_blocks(prepared)
        return set_cache_control(prepared, mode=self.config.set_cache_control)

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
            with attempt:
                response = self._query(self._prepare_messages_for_api(messages), **kwargs)
        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        # Note: all model.query() implementations must persist the response and cost on FormatError.
        try:
            actions = self._parse_actions(response)
        except FormatError as e:
            e.messages[0]["extra"].update(cost_output)
            try:
                e.messages[0]["extra"]["response"] = response.model_dump(mode="json")
            except Exception:
                # model_dump failed (e.g. unserializable object); fall back to repr
                # so the spec contract ("response MUST be persisted") holds unconditionally.
                e.messages[0]["extra"]["response"] = repr(response)
            raise
        message = response.choices[0].message.model_dump()
        message["extra"] = {
            "actions": actions,
            "response": response.model_dump(),
            **cost_output,
            "timestamp": time.time(),
        }
        return message

    def query_text(self, messages: list[dict]) -> dict:
        """Query the model for a plain text reply without parsing actions (used for context compaction)."""
        for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
            with attempt:
                response = self._query(self._prepare_messages_for_api(messages), **self.query_text_kwargs)
        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        return {
            "role": "assistant",
            "content": response.choices[0].message.content or "",
            "extra": {"response": response.model_dump(), **cost_output, "timestamp": time.time()},
        }

    def _calculate_cost(self, response) -> dict[str, float]:
        """Fork change: a model that LiteLLM cannot price (unregistered, free tier, or
        returning cost 0) no longer kills the run in the default mode; it warns and
        continues. `cost_tracking: 'error'` restores the strict upstream behavior."""
        cost = 0.0
        try:
            cost = litellm.completion_cost(response, model=self.config.model_name)
            if cost <= 0.0:
                cost = 0.0
                if self.config.cost_tracking == "error":
                    raise ValueError(f"Cost must be > 0.0, got {cost}")
                if self.config.cost_tracking != "ignore_errors":
                    logger.warning(
                        "Cost for %r is 0.0 (free or unregistered model); continuing.",
                        self.config.model_name,
                    )
        except Exception as e:
            cost = 0.0
            msg = (
                f"Error calculating cost for model {self.config.model_name}: {e}, perhaps it's not registered? "
                "Cost tracking mode 'default' warns and continues; set cost_tracking: 'error' to make this "
                "fatal, or 'ignore_errors' to silence the warning."
            )
            if self.config.cost_tracking == "error":
                logger.critical(msg)
                raise RuntimeError(msg) from e
            if self.config.cost_tracking != "ignore_errors":
                logger.warning(msg)
        return {"cost": cost}

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls from the response. Raises FormatError if unknown tool."""
        tool_calls = response.choices[0].message.tool_calls or []
        return parse_toolcall_actions(
            tool_calls,
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": response.choices[0].finish_reason},
        )

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""
        actions = message.get("extra", {}).get("actions", [])
        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
