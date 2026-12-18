"""Local VLM tool loop with explicit cancellation and validated media/tools."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field as dataclass_field, is_dataclass
from uuid import uuid4
from itertools import count
from typing import Any, Callable, Mapping, Sequence

from .ports import ModelClient


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Local tool output with explicit media, never base64 hidden inside JSON."""
    content: Any
    media: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ModelResponse:
    content: Any = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "complete"
    request_id: str | None = None
    usage: Mapping[str, Any] | None = None
    # Adapter-private continuation handle. It is carried only between the client
    # and its next request, and is intentionally absent from progress/results.
    provider_state: Any = dataclass_field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class AgentResult:
    status: str
    output: Mapping[str, Any] | None
    reason: str
    request_ids: tuple[str, ...] = ()
    usage: tuple[Mapping[str, Any], ...] = ()
    fatal: bool = False


class VlmAgent:
    """Runs validated, whitelist-only local tools around an injected client."""

    def __init__(
        self,
        client: ModelClient,
        roles: Mapping[str, Mapping[str, Any]],
        tools: Mapping[str, Callable[..., Any]],
        *,
        tool_schemas: Mapping[str, Mapping[str, type]] | None = None,
        allowed_media_scopes: Sequence[str] = (),
        progress: Callable[..., None] | None = None,
    ):
        self._client = client
        self._roles = roles
        self._tools = tools
        self._tool_schemas = dict(tool_schemas or {})
        self._media_scopes = frozenset(allowed_media_scopes)
        if self._media_scopes - {"robot_rgb", "demo"}:
            raise ValueError("unsupported media scope")
        self._progress = progress

    def _publish(self, kind: str, *, role: str, request_id: str | None = None,
                 public: Any = None) -> None:
        """Publish bounded public activity; visualization can never affect work."""
        if self._progress is None:
            return
        try:
            self._progress(kind, role=role, request_id=request_id,
                           public=self._public_value(public))
        except Exception:
            pass

    def _public_value(self, value: Any) -> Any:
        """Remove private request/media fields without truncating trace content."""
        redacted = {"prompt", "system", "messages", "context", "media", "data",
                    "image", "images", "credential", "credentials", "api_key", "token"}

        def clean(item: Any) -> Any:
            if is_dataclass(item) and not isinstance(item, type):
                return clean(asdict(item))
            if isinstance(item, Mapping):
                rows = {}
                for key, child in item.items():
                    name = str(key)
                    lowered = name.lower()
                    sensitive = (lowered in redacted or "credential" in lowered or "api_key" in lowered
                                 or lowered.endswith("token") or lowered == "authorization")
                    rows[name] = "[redacted]" if sensitive else clean(child)
                return rows
            if isinstance(item, (list, tuple)):
                return [clean(child) for child in item]
            if isinstance(item, str):
                return item
            if item is None or type(item) in {bool, int, float}:
                return item
            return f"<{type(item).__name__}>"

        return clean(value)

    def run(self, role: str, context: Mapping[str, Any], *, cancel: Any | None = None,
            media: Sequence[Mapping[str, Any]] = ()) -> AgentResult:
        role_cfg = self._roles.get(role)
        if role_cfg is None:
            return AgentResult("error", None, f"unknown role: {role}")
        allowed = tuple(role_cfg.get("allowed_tools", ()))
        if any(name not in self._tools for name in allowed):
            return AgentResult("error", None, "role names an unavailable local tool")
        try:
            text = self._json(context)
            images = self._validated_media(media)
        except (TypeError, ValueError) as exc:
            return AgentResult("error", None, f"invalid or unauthorized input: {exc}", fatal=True)
        # These are our ModelClient blocks, not a claim about any provider wire
        # format. The eventual authorized SDK adapter must translate explicitly.
        content = [{"type": "text", "text": text}, *images] if images else text
        messages: list[Mapping[str, Any]] = [
            {"role": "system", "content": str(role_cfg.get("prompt", ""))},
            {"role": "user", "content": content},
        ]
        tool_defs = tuple(
            {
                "name": name,
                "description": self._tools[name].__doc__ or "project-local read/analysis tool",
                "input_schema": {
                    "type": "object",
                    "properties": {key: {"type": self._json_type(kind)} for key, kind in self._tool_schemas.get(name, {}).items()},
                    "required": list(self._tool_schemas.get(name, {})),
                    "additionalProperties": False,
                },
            }
            for name in allowed
        )
        request_ids: list[str] = []
        usage: list[Mapping[str, Any]] = []
        source_context = self._source_context(context, media)
        self._publish("role_start", role=role,
                      public={"media_frames": len(images), "source_context": source_context})

        for round_index in count():
            if self._cancelled(cancel):
                self._publish("request_cancelled", role=role,
                              public={"reason": "cancelled before model request"})
                return AgentResult("cancelled", None, "cancelled", tuple(request_ids), tuple(usage))
            local_request_id = str(uuid4())
            self._publish("request_start", role=role, request_id=local_request_id,
                          public={"local_request_id": local_request_id, "round": round_index,
                                  "allowed_tools": list(allowed), "source_context": source_context})
            try:
                raw = self._client.complete(
                    messages, tool_defs, cancel=cancel,
                    public_event=lambda kind, public: self._publish(
                        kind, role=role, request_id=local_request_id, public=public),
                )
                response = self._coerce_response(raw)
            except Exception as exc:  # adapter failures cannot become success
                if self._cancelled(cancel):
                    self._publish("request_cancelled", role=role, request_id=local_request_id,
                                  public={"reason": "cancelled during model request"})
                    return AgentResult("cancelled", None, "cancelled during model request", tuple(request_ids), tuple(usage))
                self._publish("request_error", role=role, request_id=local_request_id,
                              public={"error": type(exc).__name__})
                return AgentResult("unknown", None, f"model client failed: {type(exc).__name__}", tuple(request_ids), tuple(usage))
            if self._cancelled(cancel):
                self._publish("request_cancelled", role=role, request_id=local_request_id,
                              public={"reason": "cancelled after model response"})
                return AgentResult("cancelled", None, "cancelled after model response", tuple(request_ids), tuple(usage))
            if response.request_id:
                request_ids.append(response.request_id)
            self._publish("public_output", role=role, request_id=local_request_id,
                          public={"local_request_id": local_request_id,
                                  "provider_request_id": response.request_id,
                                  "content": response.content})
            self._publish("request_result", role=role, request_id=local_request_id,
                          public={"local_request_id": local_request_id,
                                  "provider_request_id": response.request_id,
                                  "round": round_index, "finish_reason": response.finish_reason,
                                  "tool_call_count": len(response.tool_calls)})
            if response.usage:
                usage.append(response.usage)
            if response.finish_reason not in {"complete", "tool_calls", "stop"}:
                return AgentResult("unknown", None, f"incomplete response: {response.finish_reason}", tuple(request_ids), tuple(usage))
            calls = response.tool_calls or self._fallback_calls(response.content)
            if calls:
                messages.append({"role": "assistant", "content": response.content or "", "tool_calls": calls,
                                 "provider_state": response.provider_state})
                tool_images = []
                for call in calls:
                    self._publish("tool_call", role=role, request_id=local_request_id,
                                  public={"local_request_id": local_request_id,
                                          "provider_request_id": response.request_id,
                                          "call_id": call.call_id, "name": call.name,
                                          "arguments": call.arguments})
                    if call.name not in allowed:
                        return AgentResult("error", None, f"tool not allowed: {call.name}", tuple(request_ids), tuple(usage), fatal=True)
                    try:
                        self._validate_tool_arguments(call)
                        result = self._tools[call.name](**dict(call.arguments))
                    except Exception as exc:
                        result = {"status": "error", "error": type(exc).__name__}
                    if self._cancelled(cancel):
                        return AgentResult("cancelled", None, "cancelled after tool", tuple(request_ids), tuple(usage))
                    try:
                        if isinstance(result, ToolResult):
                            result_images = self._validated_media(result.media)
                            result_text = self._json(result.content)
                            tool_images.extend(result_images)
                        else:
                            result_text = self._json(result)
                    except (TypeError, ValueError) as exc:
                        return AgentResult("error", None, f"invalid or unauthorized tool result: {exc}",
                                           tuple(request_ids), tuple(usage), fatal=True)
                    messages.append({"role": "tool", "tool_call_id": call.call_id, "name": call.name, "content": result_text})
                    self._publish("tool_result", role=role, request_id=local_request_id,
                                  public={"local_request_id": local_request_id,
                                          "provider_request_id": response.request_id,
                                          "call_id": call.call_id, "name": call.name,
                                          "summary": result.content if isinstance(result, ToolResult) else result})
                if tool_images:
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": "Frames returned by the preceding local tools; use their source IDs and timestamps."},
                        *tool_images]})
                continue
            try:
                output = self._structured(response.content)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                return AgentResult("unknown", None, f"invalid structured output: {exc}", tuple(request_ids), tuple(usage))
            self._publish("validated_action", role=role, request_id=local_request_id,
                          public={"local_request_id": local_request_id,
                                  "provider_request_id": response.request_id,
                                  "output": output})
            return AgentResult("complete", output, "validated", tuple(request_ids), tuple(usage))

    @staticmethod
    def _source_context(context: Mapping[str, Any], media: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Whitelist actual source identities/times without copying media or context."""
        rows: list[dict[str, Any]] = []
        frames = context.get("frames", ())
        if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes, bytearray)):
            for frame in frames:
                if not isinstance(frame, Mapping):
                    continue
                source = {key: frame[key] for key in
                          ("source_id", "frame_id", "timestamp_s", "timestamp", "vision_index",
                           "segment_id", "reference_id") if key in frame}
                if source:
                    rows.append(source)
        for item in media:
            if not isinstance(item, Mapping):
                continue
            source = {key: item[key] for key in ("scope", "frame_id", "timestamp_s") if key in item}
            if source and source not in rows:
                rows.append(source)
        return rows

    def _validated_media(self, media: Sequence[Mapping[str, Any]]) -> list[dict]:
        import base64
        import binascii
        import math
        images = []
        for item in media:
            if not isinstance(item, Mapping) or set(item) != {"scope", "media_type", "data", "frame_id", "timestamp_s"}:
                raise ValueError("media block schema mismatch")
            if item["scope"] not in self._media_scopes:
                raise ValueError("media scope is not authorized")
            if item["media_type"] not in {"image/jpeg", "image/png"}:
                raise ValueError("only explicit JPEG/PNG frames are supported")
            if type(item["frame_id"]) is not int or item["frame_id"] < 0:
                raise ValueError("invalid media frame ID")
            timestamp = item["timestamp_s"]
            if isinstance(timestamp, bool) or not isinstance(timestamp, (float, int)) or not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("invalid media timestamp")
            data = item["data"]
            if not isinstance(data, str):
                raise ValueError("media payload must be a base64 string")
            try:
                decoded = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("invalid base64 image") from exc
            signature = b"\xff\xd8\xff" if item["media_type"] == "image/jpeg" else b"\x89PNG\r\n\x1a\n"
            if not decoded.startswith(signature):
                raise ValueError("image signature does not match media type")
            images.append({"type": "image", **dict(item)})
        return images

    def _json(self, value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))

    def _structured(self, content: Any) -> Mapping[str, Any]:
        value = json.loads(content) if isinstance(content, str) else content
        if not isinstance(value, Mapping):
            raise TypeError("expected an object")
        if set(value) == {"final"}:
            value = value["final"]
            if not isinstance(value, Mapping):
                raise TypeError("final envelope must contain an object")
        status = value.get("status")
        if status not in {"success", "failure", "unknown", "proposal"}:
            raise ValueError("missing conservative status")
        return dict(value)

    def _fallback_calls(self, content: Any) -> tuple[ToolCall, ...]:
        """Parse only the explicit fallback envelope for non-tool APIs."""
        if not isinstance(content, (str, Mapping)):
            return ()
        try:
            value = json.loads(content) if isinstance(content, str) else content
        except json.JSONDecodeError:
            return ()
        if not isinstance(value, Mapping) or set(value) != {"action"}:
            return ()
        action = value["action"]
        if not isinstance(action, Mapping) or set(action) - {"id", "tool", "arguments"}:
            return ()
        if not isinstance(action.get("tool"), str) or not isinstance(action.get("arguments", {}), Mapping):
            return ()
        return (ToolCall(str(action.get("id", "fallback")), action["tool"], dict(action.get("arguments", {}))),)

    def _validate_tool_arguments(self, call: ToolCall) -> None:
        schema = self._tool_schemas.get(call.name)
        if schema is None:
            if call.arguments:
                raise ValueError("tool arguments require an explicit local schema")
            return
        if set(call.arguments) != set(schema):
            raise ValueError("tool arguments do not exactly match schema")
        for name, expected_type in schema.items():
            value = call.arguments[name]
            if expected_type is float:
                import math
                valid = type(value) in {int, float} and math.isfinite(value)
            elif expected_type in {int, bool}:
                valid = type(value) is expected_type
            else:
                valid = isinstance(value, expected_type)
            if not valid:
                raise TypeError(f"invalid argument type: {name}")

    @staticmethod
    def _json_type(kind: type) -> str:
        if kind is str:
            return "string"
        if kind is bool:
            return "boolean"
        if kind is int:
            return "integer"
        if kind is float:
            return "number"
        if kind in {dict, Mapping}:
            return "object"
        if kind in {list, tuple, Sequence}:
            return "array"
        raise ValueError(f"unsupported tool schema type: {kind}")

    @staticmethod
    def _coerce_response(raw: Any) -> ModelResponse:
        if isinstance(raw, ModelResponse):
            return raw
        if isinstance(raw, Mapping):
            calls = tuple(
                ToolCall(str(call.get("id", "")), str(call["name"]), dict(call.get("arguments", {})))
                for call in raw.get("tool_calls", ())
            )
            return ModelResponse(raw.get("content"), calls, str(raw.get("finish_reason", "complete")), raw.get("request_id"), raw.get("usage"))
        raise TypeError("ModelClient returned an unsupported response")

    @staticmethod
    def _cancelled(cancel: Any | None) -> bool:
        if cancel is None:
            return False
        predicate = getattr(cancel, "is_set", None)
        return bool(predicate()) if callable(predicate) else bool(cancel)
