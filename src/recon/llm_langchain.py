"""Optional Drafter adapter. Imports, credentials and model creation are lazy."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from typing import Callable

from recon.access import enforce_model_input
from recon.drafter import DRAFT_MAX_TOKENS, _draft_model, _STOP_REASONS

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class LangChainDraftClient:
    model: str = field(default_factory=_draft_model)
    chat_factory: Callable | None = field(default=None, repr=False, compare=False)

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        from langsmith import tracing_context
        from langchain_core.messages import HumanMessage, SystemMessage

        with tracing_context(enabled=False):
            factory = self.chat_factory
            if factory is None:
                from langchain_anthropic import ChatAnthropic
                factory = ChatAnthropic
            chat = factory(model=self.model, max_tokens=DRAFT_MAX_TOKENS,
                           max_retries=0, api_key=os.environ.get("ANTHROPIC_API_KEY"),
                           anthropic_api_url=os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com",
                           cache=False,
                           # 1.7.13 accepts only float timeouts. A nonpositive value
                           # omits the SDK option, preserving DEFAULT_TIMEOUT (600/5s).
                           timeout=-1)
            # invoke/generate configure global callbacks, debug output and caches.
            # This private boundary is verified with pinned langchain-anthropic
            # 1.7.13; dependency upgrades require rechecking these isolation tests.
            result = chat._generate([SystemMessage(content=system), HumanMessage(content=user)],
                                    stop=None, run_manager=None)
            response = result.generations[0].message
        # Direct _generate does not merge llm_output into response_metadata.
        reason = response.response_metadata.get("stop_reason",
                                                response.response_metadata.get("finish_reason"))
        reason = reason if reason in _STOP_REASONS else "other"
        _LOG.info("draft_stop_%s", reason)
        if isinstance(response.content, str):
            return response.content
        return "".join(block["text"] for block in response.content
                       if isinstance(block, dict) and block.get("type") == "text")
