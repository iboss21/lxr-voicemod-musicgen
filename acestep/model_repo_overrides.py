"""Deployment-configurable overrides for where model weights are fetched from.

Why this exists: the model registries in this repo point at the upstream
public Hugging Face repos. A deployment may need to pull the same weights
from somewhere else instead — a private mirror under its own namespace, an
internal cache, or a fork with different checkpoints.

Doing that by editing the registries in place would mean re-resolving a
merge conflict on every upstream sync, and would bake one deployment's
choice into the source tree. Instead, deployments set an env var and the
registries defer to it.

Usage (on the machine running the engine):

    # Inline JSON
    export ACESTEP_MODEL_REPO_OVERRIDES='{"acestep-v15-xl-turbo": "myorg/my-turbo"}'

    # ...or a path to a JSON file (see configs/model_repos/ for examples)
    export ACESTEP_MODEL_REPO_OVERRIDES=/path/to/overrides.json

    # Private repos additionally need a token with read access:
    export HF_TOKEN=hf_...

Any model name not present in the overrides falls back to its upstream
default, so a partial mirror is fine — you only list what you actually host.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

_OVERRIDES_ENV = "ACESTEP_MODEL_REPO_OVERRIDES"

# Parsed once per process; overrides are deployment config and don't change
# while the server is running.
_cache: Optional[Dict[str, str]] = None


def _load_overrides() -> Dict[str, str]:
    raw = os.environ.get(_OVERRIDES_ENV, "").strip()
    if not raw:
        return {}

    try:
        if raw.startswith("{"):
            data = json.loads(raw)
        else:
            with open(raw, "r", encoding="utf-8") as handle:
                data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        # Deliberately loud but non-fatal: a malformed override should not
        # take the server down, but silently falling back to upstream repos
        # would be very confusing to debug ("why is it still downloading the
        # public weights?").
        print(f"[Model Repos] Ignoring {_OVERRIDES_ENV}: could not parse ({exc})")
        return {}

    if not isinstance(data, dict):
        print(f"[Model Repos] Ignoring {_OVERRIDES_ENV}: expected a JSON object")
        return {}

    # Keys starting with "_" are treated as comments, so the shipped JSON
    # configs can document themselves without those keys being mistaken for
    # model names.
    overrides = {str(k): str(v) for k, v in data.items() if not str(k).startswith("_")}
    if overrides:
        print(f"[Model Repos] Loaded {len(overrides)} model repo override(s) from {_OVERRIDES_ENV}")
    return overrides


def get_overrides() -> Dict[str, str]:
    """Return the configured model-name -> repo-id overrides (may be empty)."""

    global _cache
    if _cache is None:
        _cache = _load_overrides()
    return _cache


def resolve_repo_id(model_name: str, default_repo_id: str) -> str:
    """Return the repo id to fetch ``model_name`` from.

    Falls back to ``default_repo_id`` when no override is configured for
    this model, so partial mirrors work without listing every model.
    """

    resolved = get_overrides().get(model_name)
    if resolved and resolved != default_repo_id:
        print(f"[Model Repos] {model_name}: using override {resolved} (default was {default_repo_id})")
        return resolved
    return default_repo_id


def reset_cache() -> None:
    """Clear the parsed-override cache. Only needed by tests."""

    global _cache
    _cache = None
