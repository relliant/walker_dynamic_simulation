"""Responses-compatible ModelClient adapter.

The adapter translates the project's provider-neutral messages at the network
boundary. It intentionally keeps provider reasoning items private while
replaying them when a tool call continues on a subsequent request.
"""
from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from weakref import WeakKeyDictionary
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from atlas_harness.core.vlm_agent import ModelResponse, ToolCall


class ResponsesClientError(RuntimeError):
    """Sanitized provider failure which never includes credentials or bodies."""


@dataclass(frozen=True)
class ResponsesConfig:
    endpoint: str
    api_key: str = field(repr=False)
    model: str
    stream: bool = True
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Responses endpoint must be HTTP(S)")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Responses endpoint must not contain userinfo")
        if not self.api_key or not self.model:
            raise ValueError("Responses API key and model are required")
        if self.reasoning_effort is not None and not self.reasoning_effort:
            raise ValueError("reasoning effort must be nonempty when configured")
        if self.reasoning_summary is not None and not self.reasoning_summary:
            raise ValueError("reasoning summary must be nonempty when configured")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so Authorization can never cross an origin boundary."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> None:
        return None


class _ContinuationHandle:
    """Opaque identity retained for exactly as long as its conversation needs it."""
    __slots__ = ("__weakref__",)


class ResponsesModelClient:
    """Synchronous Responses-compatible implementation of ``ModelClient``.

    ``complete(messages, tools, *, cancel=None) -> ModelResponse`` imposes no
    usage deadline. Calls are single-attempt; failures reach the outer layer. A
    cancellation token is checked around protocol reads, but cannot interrupt a
    blocking urllib connect/read; callers terminate the worker process for that.
    """

    def __init__(self, config: ResponsesConfig):
        self._config = config
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(_NoRedirect)
        # Adapter-private, object-identity-bound continuation turns. VlmAgent
        # returns the opaque handle unchanged; no reasoning enters public output.
        self._continuations: WeakKeyDictionary[_ContinuationHandle, tuple[Mapping[str, Any], ...]] = WeakKeyDictionary()

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel: Any | None = None,
        public_event: Any | None = None,
    ) -> ModelResponse:
        if self._cancelled(cancel):
            raise ResponsesClientError("request cancelled")
        translated_input = self._translate_messages(messages)
        payload: dict[str, Any] = {
            "model": self._config.model,
            "input": translated_input,
            "tools": [self._translate_tool(tool) for tool in tools],
            "stream": self._config.stream,
        }
        reasoning = {key: value for key, value in (
            ("effort", self._config.reasoning_effort),
            ("summary", self._config.reasoning_summary),
        ) if value is not None}
        if reasoning:
            payload["reasoning"] = reasoning
        request = urllib.request.Request(
            self._config.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._config.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if self._config.stream else "application/json",
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=None) as response:
                content_type = response.headers.get_content_type()
                if content_type == "text/event-stream":
                    raw = self._read_sse(response, cancel, public_event)
                else:
                    raw = json.loads(self._read_json(response, cancel))
                    self._emit_response_summaries(raw, public_event, {})
                    if not self._has_public_summary(raw):
                        self._emit(public_event, "reasoning_summary_unavailable", {"status": "not provided by service"})
        except urllib.error.HTTPError as exc:
            raise ResponsesClientError(f"provider returned HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", None)
            kind = type(reason).__name__ if reason is not None else type(exc).__name__
            raise ResponsesClientError(f"provider transport failed ({kind})") from None
        except (TimeoutError, socket.timeout, json.JSONDecodeError, UnicodeError) as exc:
            raise ResponsesClientError(f"provider response failed ({type(exc).__name__})") from None
        if self._cancelled(cancel):
            raise ResponsesClientError("request cancelled")
        return self._to_model_response(raw)

    def _translate_messages(self, messages: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        translated: list[Mapping[str, Any]] = []
        fallback_call_ids: set[str] = set()
        for message in messages:
            role = message.get("role")
            if role in {"system", "developer", "user"}:
                translated.append({"role": role, "content": self._content(message.get("content"), input_side=True)})
            elif role == "assistant":
                calls = message.get("tool_calls", ())
                state = message.get("provider_state")
                if calls:
                    if state is None:
                        # Provider-neutral JSON fallback calls have no Responses
                        # function_call item. Replay their assistant text and tool
                        # result as ordinary messages instead of fabricating one.
                        if message.get("content"):
                            translated.append({"role": "assistant", "content": self._content(message["content"], input_side=True)})
                        fallback_call_ids.update(str(self._field(call, "call_id", self._field(call, "id", "")))
                                                 for call in calls)
                        continue
                    with self._lock:
                        opaque = self._continuations.get(state)
                    if opaque is None:
                        raise ResponsesClientError("tool continuation is unavailable")
                    expected = {str(item.get("call_id", item.get("id", "")))
                                for item in opaque if item.get("type") == "function_call"}
                    supplied = {str(self._field(call, "call_id", self._field(call, "id", "")))
                                for call in calls}
                    if not supplied or supplied != expected:
                        raise ResponsesClientError("tool continuation does not match calls")
                    translated.extend(opaque)
                elif message.get("content"):
                    translated.append({"role": "assistant", "content": self._content(message["content"], input_side=True)})
            elif role == "tool":
                call_id = str(message.get("tool_call_id", ""))
                if call_id in fallback_call_ids:
                    translated.append({"role": "user", "content": self._content(
                        f"Local tool {message.get('name', '')} result: {message.get('content', '')}", input_side=True)})
                    fallback_call_ids.remove(call_id)
                else:
                    translated.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": str(message.get("content", "")),
                    })
            else:
                raise ValueError("unsupported ModelClient message role")
        return translated

    def _content(self, content: Any, *, input_side: bool) -> list[Mapping[str, Any]]:
        if isinstance(content, str):
            return [{"type": "input_text" if input_side else "output_text", "text": content}]
        if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
            raise TypeError("message content must be text or content blocks")
        blocks: list[Mapping[str, Any]] = []
        for block in content:
            if not isinstance(block, Mapping):
                raise TypeError("content block must be a mapping")
            kind = block.get("type")
            if kind == "text":
                blocks.append({"type": "input_text" if input_side else "output_text", "text": str(block.get("text", ""))})
            elif kind == "image" and input_side:
                media_type = str(block.get("media_type", ""))
                data = str(block.get("data", ""))
                blocks.append({"type": "input_image", "image_url": f"data:{media_type};base64,{data}", "detail": "auto"})
            else:
                raise ValueError("unsupported ModelClient content block")
        return blocks

    @staticmethod
    def _translate_tool(tool: Mapping[str, Any]) -> Mapping[str, Any]:
        # VlmAgent emits ``input_schema``; Responses calls the same JSON Schema
        # field ``parameters``. Its generated schemas are all-required and deny
        # extra properties, so strict mode is valid. External callers may supply
        # optional/non-closed schemas and must not have strictness forced on them.
        schema = tool.get("input_schema", {"type": "object", "properties": {}})
        if not isinstance(schema, Mapping):
            raise TypeError("tool input_schema must be a mapping")
        properties = schema.get("properties", {})
        required = schema.get("required", ())
        strict = (schema.get("type") == "object" and isinstance(properties, Mapping)
                  and set(required) == set(properties) and schema.get("additionalProperties") is False)
        return {
            "type": "function",
            "name": str(tool["name"]),
            "description": str(tool.get("description", "")),
            "parameters": dict(schema),
            "strict": strict,
        }

    def _read_sse(self, response: Any, cancel: Any | None, public_event: Any | None) -> Mapping[str, Any]:
        completed: Mapping[str, Any] | None = None
        data_lines: list[str] = []
        emitted: dict[tuple[str, int], str] = {}
        for raw_line in response:
            self._check_cancel(cancel)
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line:
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                continue
            if not data_lines:
                continue
            data = "\n".join(data_lines)
            data_lines.clear()
            if data == "[DONE]":
                break
            event = json.loads(data)
            event_type = event.get("type")
            self._emit_public_summaries(event, public_event, emitted)
            if event_type == "response.completed" and isinstance(event.get("response"), Mapping):
                completed = event["response"]
                self._emit_response_summaries(completed, public_event, emitted)
            elif event_type in {"error", "response.failed"}:
                raise ResponsesClientError("provider stream reported failure")
            elif event_type in {"response.incomplete", "response.cancelled"}:
                raise ResponsesClientError("provider stream reported incomplete response")
        self._check_cancel(cancel)
        if completed is None or completed.get("status", "completed") != "completed":
            raise ResponsesClientError("provider stream ended without a completed response")
        if not emitted:
            self._emit(public_event, "reasoning_summary_unavailable", {"status": "not provided by service"})
        return completed

    @staticmethod
    def _emit(public_event: Any | None, kind: str, public: Mapping[str, Any]) -> None:
        if public_event is None:
            return
        try:
            public_event(kind, public=public)
        except Exception:
            pass

    @classmethod
    def _emit_summary(cls, public_event: Any | None, emitted: dict[tuple[str, int], str],
                      item_id: Any, index: int, text: Any, *, delta: bool = False) -> None:
        if not isinstance(text, str) or not text:
            return
        key = (str(item_id or ""), index)
        previous = emitted.get(key, "")
        update = "append"
        if delta:
            # Identical consecutive chunks are real repeated text, not duplicates.
            emitted[key], value = previous + text, text
        else:
            emitted[key] = text
            if text.startswith(previous):
                value = text[len(previous):]
            else:
                # Preserve a provider correction explicitly rather than claiming
                # its incompatible final text was a suffix of the streamed text.
                value, update = text, "replace"
        if value:
            cls._emit(public_event, "reasoning_summary", {
                "summary": value, "summary_index": index, "item_id": key[0], "update": update})

    @classmethod
    def _emit_public_summaries(cls, event: Mapping[str, Any], public_event: Any | None,
                               emitted: dict[tuple[str, int], str]) -> None:
        # Accept only explicitly public summary fields, never raw reasoning or
        # opaque continuation data. Done/completed events carry cumulative text.
        item = event.get("item") if isinstance(event.get("item"), Mapping) else event
        item_id = item.get("id", event.get("item_id", ""))
        kind = str(event.get("type", ""))
        index = int(event.get("summary_index", 0))
        if kind in {"response.reasoning_summary_text.delta", "response.reasoning_summary.delta"}:
            cls._emit_summary(public_event, emitted, item_id, index, event.get("delta"), delta=True)
            return
        if kind in {"response.reasoning_summary_text.done", "response.reasoning_summary.done"}:
            cls._emit_summary(public_event, emitted, item_id, index, event.get("text"))
        if kind == "response.reasoning_summary_part.done":
            part = event.get("part")
            if isinstance(part, Mapping):
                cls._emit_summary(public_event, emitted, item_id, index, part.get("text"))
        summary = event.get("summary", item.get("summary"))
        if isinstance(summary, str):
            cls._emit_summary(public_event, emitted, item_id, index, summary)
        elif isinstance(summary, Sequence) and not isinstance(summary, (str, bytes, bytearray)):
            for index, value in enumerate(summary):
                cls._emit_summary(public_event, emitted, item_id, index,
                                  value.get("text") if isinstance(value, Mapping) else value)

    @staticmethod
    def _has_public_summary(response: Mapping[str, Any]) -> bool:
        return any(isinstance(item, Mapping) and item.get("type") == "reasoning" and item.get("summary")
                   for item in response.get("output", ()))

    @classmethod
    def _emit_response_summaries(cls, response: Mapping[str, Any], public_event: Any | None,
                                 emitted: dict[tuple[str, int], str]) -> None:
        for item in response.get("output", ()):
            if not isinstance(item, Mapping) or item.get("type") != "reasoning":
                continue
            summary = item.get("summary")
            if isinstance(summary, Sequence) and not isinstance(summary, (str, bytes, bytearray)):
                for index, value in enumerate(summary):
                    cls._emit_summary(public_event, emitted, item.get("id"), index,
                                      value.get("text") if isinstance(value, Mapping) else value)
            elif isinstance(summary, str):
                cls._emit_summary(public_event, emitted, item.get("id"), 0, summary)

    def _read_json(self, response: Any, cancel: Any | None) -> str:
        chunks: list[bytes] = []
        while True:
            self._check_cancel(cancel)
            chunk = response.read(65_536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")

    @classmethod
    def _check_cancel(cls, cancel: Any | None) -> None:
        if cls._cancelled(cancel):
            raise ResponsesClientError("request cancelled")

    def _to_model_response(self, response: Mapping[str, Any]) -> ModelResponse:
        status = str(response.get("status", "completed"))
        if status != "completed":
            raise ResponsesClientError(f"provider returned {status or 'incomplete'} response")
        output = response.get("output", ())
        if not isinstance(output, Sequence):
            raise ResponsesClientError("provider response has invalid output")
        texts: list[str] = []
        calls: list[ToolCall] = []
        opaque: list[Mapping[str, Any]] = []
        for item in output:
            if not isinstance(item, Mapping):
                continue
            item_type = item.get("type")
            if item_type == "message":
                for block in item.get("content", ()):
                    if isinstance(block, Mapping) and block.get("type") in {"output_text", "text"}:
                        texts.append(str(block.get("text", "")))
                # Preserve assistant output that coexists with function calls when
                # replaying the provider's complete output turn.
                opaque.append(dict(item))
            elif item_type == "function_call":
                arguments = item.get("arguments", "{}")
                try:
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                except json.JSONDecodeError:
                    raise ResponsesClientError("provider returned invalid function arguments") from None
                if not isinstance(parsed, Mapping):
                    raise ResponsesClientError("provider returned non-object function arguments")
                calls.append(ToolCall(str(item.get("call_id", item.get("id", ""))), str(item.get("name", "")), dict(parsed)))
                opaque.append(dict(item))
            elif item_type == "reasoning":
                opaque.append(dict(item))
        provider_state = None
        if calls:
            provider_state = _ContinuationHandle()
            with self._lock:
                self._continuations[provider_state] = tuple(opaque)
        finish_reason = "tool_calls" if calls else "complete"
        usage = response.get("usage")
        return ModelResponse(
            content="".join(texts) if texts else None,
            tool_calls=tuple(calls),
            finish_reason=finish_reason,
            request_id=str(response["id"]) if response.get("id") is not None else None,
            usage=dict(usage) if isinstance(usage, Mapping) else None,
            provider_state=provider_state,
        )

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)

    @staticmethod
    def _cancelled(cancel: Any | None) -> bool:
        if cancel is None:
            return False
        predicate = getattr(cancel, "is_set", None)
        return bool(predicate()) if callable(predicate) else bool(cancel)
