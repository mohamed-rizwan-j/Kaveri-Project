"""Backward-compatible imports for the shared client in :mod:`src.llm_client`."""

from src.llm_client import Conversation, LLMClient, Reply, RunLog, tool_spec

__all__ = ["Conversation", "LLMClient", "Reply", "RunLog", "tool_spec"]
