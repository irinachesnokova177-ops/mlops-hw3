"""Fixed versioned profiles; user/model input cannot select a filesystem path."""
import json
import os
from pathlib import Path
import re


NAMES = ("baseline", "candidate")
ACTIVE_PATH = Path("/srv/local-config/active.json")


def selected_name(explicit=None):
    name = explicit if explicit is not None else os.environ.get("NIMBUS_AGENT_CONFIG")
    if name is None:
        if ACTIVE_PATH.is_file():
            if ACTIVE_PATH.stat().st_size > 2048:
                raise ValueError("Invalid active profile")
            value = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or set(value) != {"profile"}:
                raise ValueError("Invalid active profile")
            name = value["profile"]
        else:
            name = "baseline"
    if name not in NAMES:
        raise ValueError("Choose baseline or candidate")
    return name


def specification(explicit=None):
    name = selected_name(explicit)
    raw = Path(__file__).with_name("agent_profiles.json").read_bytes()
    if len(raw) > 8192:
        raise ValueError("Oversized profile specification")
    spec = json.loads(raw)
    if (not isinstance(spec, dict) or spec.get("schema_version") != 1
            or not isinstance(spec.get("profiles"), dict) or set(spec["profiles"]) != set(NAMES)):
        raise ValueError("Invalid profile specification")
    for profile in spec["profiles"].values():
        if not isinstance(profile, dict) or set(profile) != {"config_version", "prompt_version", "prompt_suffix"}:
            raise ValueError("Invalid profile fields")
        if any(not isinstance(profile.get(key), str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", profile[key])
               for key in ("config_version", "prompt_version")):
            raise ValueError("Invalid profile version")
        if not isinstance(profile["prompt_suffix"], str) or len(profile["prompt_suffix"].encode("utf-8")) > 512:
            raise ValueError("Invalid profile prompt suffix")
    return name, dict(spec["profiles"][name])
