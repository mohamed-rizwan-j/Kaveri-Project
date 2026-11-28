import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from src.llm_client import Conversation, LLMClient, RunLog


def make_client(create, **kwargs):
    api = NS(chat=NS(completions=NS(create=create)))
    return LLMClient(client=api, **kwargs)


def rate_limit(headers=None):
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


def stream_chunk(content=None, tool_calls=None, model=None):
    delta = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(delta=delta)], model=model)


def tool_delta(index, call_id=None, name=None, arguments=None):
    return NS(index=index, id=call_id, function=NS(name=name, arguments=arguments))


def test_client_reads_ollama_configuration_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_API_KEY", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    client = make_client(lambda **_kwargs: None)
    assert client.base_url == "http://localhost:11434/v1"
    assert client.api_key == "ollama"
    assert client.model == "qwen2.5:7b"


def test_conversation_stores_all_supported_message_roles():
    conversation = Conversation(make_client(lambda **_kwargs: None), system="system", conversation_id="test")
    conversation.add_user_message("user")
    conversation.add_assistant_message("assistant")
    conversation.add_tool_message("result", "call-1", "lookup")
    assert [message["role"] for message in conversation.get_messages()] == ["system", "user", "assistant", "tool"]
    assert conversation.messages[-1]["tool_call_id"] == "call-1"


def test_streaming_combines_text_chunks_and_counts_chunks():
    chunks = [stream_chunk("Hello"), stream_chunk(" world"), NS(choices=[], model="test-model")]
    client = make_client(lambda **_kwargs: iter(chunks))
    received = []
    reply = client.chat([{"role": "user", "content": "hello"}], on_token=received.append)
    assert reply.content == "Hello world"
    assert received == ["Hello", " world"]
    assert reply.chunks == 3
    assert reply.streamed is True
    assert reply.model == "test-model"


def test_rate_limit_retries_two_times_then_succeeds(monkeypatch):
    outcomes = [rate_limit(), rate_limit(), NS(choices=[], model="m")]
    calls = []
    sleeps = []

    def create(**kwargs):
        calls.append(kwargs)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    log_events = []
    class MemoryLog:
        def write(self, **event):
            log_events.append(event)

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    client = LLMClient(client=NS(chat=NS(completions=NS(create=create))), log=MemoryLog())
    result = client.chat([], stream=False)
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert len(log_events) == 2
    assert log_events == [
        {"event": "retry", "status": 429, "attempt": 1, "wait_s": 1.0},
        {"event": "retry", "status": 429, "attempt": 2, "wait_s": 2.0},
    ]
    assert result.content == ""


def test_retry_uses_exponential_delays(monkeypatch):
    attempts = {"count": 0}
    sleeps = []

    def create(**_kwargs):
        attempts["count"] += 1
        if attempts["count"] < 5:
            raise rate_limit()
        return NS(choices=[], model="m")

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    client = make_client(create)
    client.chat([], stream=False)
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_retry_stops_after_five_total_attempts(monkeypatch):
    attempts = []

    def create(**_kwargs):
        attempts.append(1)
        raise rate_limit()

    sleeps = []
    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    client = make_client(create)
    with pytest.raises(openai.RateLimitError):
        client.chat([], stream=False)
    assert len(attempts) == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_retry_after_header_is_respected(monkeypatch):
    attempts = {"count": 0}
    sleeps = []

    def create(**_kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise rate_limit({"Retry-After": "3.5"})
        return NS(choices=[], model="m")

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    client = make_client(create)
    client.chat([], stream=False)
    assert sleeps == [3.5]


def test_invalid_retry_after_uses_exponential_backoff(monkeypatch):
    attempts = []
    sleeps = []

    def create(**_kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise rate_limit({"Retry-After": "not-a-delay"})
        return NS(choices=[], model="m")

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    make_client(create).chat([], stream=False)
    assert sleeps == [1.0]


def test_retry_after_http_date_is_respected(monkeypatch):
    attempts = []
    sleeps = []
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=60)
    retry_after = format_datetime(retry_at, usegmt=True)

    def create(**_kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise rate_limit({"Retry-After": retry_after})
        return NS(choices=[], model="m")

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    make_client(create).chat([], stream=False)
    assert 59.0 <= sleeps[0] <= 60.0


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, openai.BadRequestError),
        (401, openai.AuthenticationError),
        (403, openai.PermissionDeniedError),
        (404, openai.NotFoundError),
        (500, openai.InternalServerError),
    ],
)
def test_non_429_http_errors_are_propagated_without_retry(status, error_type):
    attempts = []

    def create(**_kwargs):
        attempts.append(1)
        request = httpx.Request("POST", "http://localhost/v1/chat/completions")
        response = httpx.Response(status, request=request)
        raise error_type("API request failed", response=response, body=None)

    client = make_client(create)
    with pytest.raises(error_type):
        client.chat([], stream=False)
    assert len(attempts) == 1


def test_rate_limit_exception_with_non_429_status_is_not_retried(monkeypatch):
    attempts = []
    sleeps = []

    def create(**_kwargs):
        attempts.append(1)
        request = httpx.Request("POST", "http://localhost/v1/chat/completions")
        response = httpx.Response(500, request=request)
        raise openai.RateLimitError("unexpected status", response=response, body=None)

    monkeypatch.setattr("src.llm_client.time.sleep", sleeps.append)
    client = make_client(create)
    with pytest.raises(openai.RateLimitError):
        client.chat([], stream=False)
    assert len(attempts) == 1
    assert sleeps == []


def test_max_attempts_cannot_exceed_five():
    with pytest.raises(ValueError, match="between 1 and 5"):
        make_client(lambda **_kwargs: None, max_attempts=6)


def test_streamed_tool_arguments_are_joined_by_tool_index():
    chunks = [
        stream_chunk(tool_calls=[tool_delta(0, "call_1", "get_", '{"country":')]),
        stream_chunk(tool_calls=[tool_delta(0, None, "revenue", '"Germany",')]),
        stream_chunk(tool_calls=[tool_delta(0, None, None, '"year":2024}')]),
    ]
    reply = make_client(lambda **_kwargs: iter(chunks)).chat([], tools=[{"type": "function"}])
    assert reply.tool_calls == [{"id": "call_1", "name": "get_revenue", "arguments": {"country": "Germany", "year": 2024}}]


def test_tool_response_uses_matching_id_and_is_sent_back_to_model():
    calls = []
    replies = [
        NS(content="", tool_calls=[{"id": "actual-call-id", "name": "lookup", "arguments": {"key": "x"}}],
           model="m", streamed=True, chunks=2, latency_ms=1),
        NS(content="Found it.", tool_calls=[], model="m", streamed=True, chunks=3, latency_ms=2),
    ]

    class FakeClient:
        log = RunLog()
        def chat(self, messages, **_kwargs):
            calls.append([dict(message) for message in messages])
            return replies.pop(0)

    conversation = Conversation(FakeClient(), functions={"lookup": lambda key: {"value": key}})
    assert conversation.ask("find x") == "Found it."
    assistant_tool_message = next(
        message for message in calls[1]
        if message["role"] == "assistant" and message.get("tool_calls")
    )
    assert assistant_tool_message["tool_calls"][0]["id"] == "actual-call-id"
    tool_message = next(message for message in calls[1] if message["role"] == "tool")
    assert tool_message["tool_call_id"] == "actual-call-id"
    assert json.loads(tool_message["content"]) == {"value": "x"}
    assert calls[1].index(assistant_tool_message) < calls[1].index(tool_message)
    assert [message["role"] for message in conversation.messages] == [
        "user", "assistant", "tool", "assistant"
    ]
    assert conversation.messages[-2]["tool_call_id"] == "actual-call-id"
    assert conversation.messages[-1]["content"] == "Found it."


def test_conversation_can_disable_tools_for_a_turn():
    received = []

    class FakeClient:
        log = RunLog()
        def chat(self, messages, **kwargs):
            received.append(kwargs.get("tools"))
            return NS(content="I can help.", tool_calls=[], model="m", streamed=True, chunks=2, latency_ms=1)

    conversation = Conversation(FakeClient(), tools=[{"type": "function"}])
    assert conversation.ask("What can you do?", allow_tools=False) == "I can help."
    assert received == [None]


def test_tool_arguments_are_converted_to_registered_function_types():
    seen = []
    replies = [
        NS(content="", tool_calls=[{"id": "typed-call", "name": "year_tool", "arguments": {"year": "2024"}}],
           model="m", streamed=True, chunks=2, latency_ms=1),
        NS(content="Done.", tool_calls=[], model="m", streamed=True, chunks=2, latency_ms=1),
    ]

    def year_tool(year: int):
        seen.append((year, type(year)))
        return year

    class FakeClient:
        log = RunLog()
        def chat(self, _messages, **_kwargs):
            return replies.pop(0)

    conversation = Conversation(FakeClient(), functions={"year_tool": year_tool})
    assert conversation.ask("Run for 2024") == "Done."
    assert seen == [(2024, int)]


def test_runlog_appends_valid_jsonl(tmp_path):
    path = tmp_path / "events.jsonl"
    log = RunLog(path)
    log.write(role="user", content="hello")
    log.write(event="retry", status=429)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"role": "user", "content": "hello"}, {"event": "retry", "status": 429}]
