"""Explicit configuration and factory for the approved VLM provider."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from atlas_harness.adapters.responses import ResponsesConfig, ResponsesModelClient
import yaml

from .walker import ROOT


def load_vlm_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load non-secret provider settings; credentials remain environment-only."""
    config = yaml.safe_load(Path(path or ROOT / "configs/services/vlm.yaml").read_text())
    if config.get("provider") != "responses":
        raise ValueError("configured VLM provider is not responses-compatible")
    return config


def create_model_client(
    config: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ResponsesModelClient:
    """Create a client using exported credentials at creation time.

    BASE_URL is treated as an API base and ``/responses`` is appended unless
    it already names that endpoint. ``responses_path`` can explicitly override
    the suffix. No dotenv files are read by production code.
    """
    values = dict(config or load_vlm_config())
    env = os.environ if environ is None else environ
    endpoint = _responses_endpoint(
        _required_env(env, str(values.get("base_url_env", "BASE_URL"))),
        values.get("responses_path"),
    )
    return ResponsesModelClient(ResponsesConfig(
        endpoint=endpoint,
        api_key=_required_env(env, str(values.get("api_key_env", "API_KEY"))),
        model=_required_env(env, str(values.get("model_env", "API_MODEL"))),
        stream=bool(values.get("stream", True)),
        reasoning_effort=_optional_env(env, str(values.get("reasoning_effort_env", "API_REASONING_EFFORT"))),
        reasoning_summary=_optional_env(env, str(values.get("reasoning_summary_env", "API_REASONING_SUMMARY"))),
    ))


def _responses_endpoint(base_url: str, configured_path: Any = None) -> str:
    from urllib.parse import urlsplit, urlunsplit
    parsed = urlsplit(base_url)
    if parsed.query or parsed.fragment:
        raise ValueError("BASE_URL must not contain query or fragment")
    path = parsed.path.rstrip("/")
    if configured_path is not None:
        suffix = str(configured_path).strip("/")
        if not suffix:
            raise ValueError("responses_path override must not be empty")
        path = path + "/" + suffix
    elif path.rsplit("/", 1)[-1] != "responses":
        path = path + "/responses"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _optional_env(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name)
    return value if value else None


def _required_env(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "")
    if not value:
        raise RuntimeError(f"required VLM environment variable is not exported: {name}")
    return value
