"""One validated source of public model settings for the gateway and both workers."""
import json
import os
import re
from pathlib import Path

DEFAULT = Path(__file__).with_name("models.json")
MODES = ("daily", "flash", "max", "muse")
_OPTIONAL = {"mmproj_file", "mtp_file", "lora_file", "lora_scale"}
_REQUIRED = {"hf_repo", "model_file", "ctx_size", "min_bytes"}
_FILENAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._+-]{0,195}\.gguf")


def load_catalog(path=None):
    config = Path(path or os.getenv("COLAB_MODELS_CONFIG") or DEFAULT)
    entries = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or set(entries) != set(MODES):
        raise ValueError(f"Expected model profiles {MODES}")
    sources = {}
    for mode, row in entries.items():
        if not isinstance(row, dict) or not _REQUIRED <= row.keys() or row.keys() - _REQUIRED - _OPTIONAL:
            raise ValueError(f"Invalid fields for {mode}")
        if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", row["hf_repo"], re.ASCII):
            raise ValueError(f"Invalid repository for {mode}")
        if type(row["ctx_size"]) is not int or not 1024 <= row["ctx_size"] <= 1048576:
            raise ValueError(f"Invalid context window for {mode}")
        if type(row["min_bytes"]) is not int or row["min_bytes"] < 1:
            raise ValueError(f"Invalid minimum size for {mode}")
        if not 0 <= float(row.get("lora_scale", 1)) <= 4:
            raise ValueError(f"Invalid adapter weight for {mode}")
        for key in ("model_file", "mmproj_file", "mtp_file", "lora_file"):
            if key not in row:
                continue
            filename = row[key]
            if not isinstance(filename, str) or not _FILENAME.fullmatch(filename):
                raise ValueError(f"Invalid {key} for {mode}")
            if sources.setdefault(filename, row["hf_repo"]) != row["hf_repo"]:
                raise ValueError(f"Ambiguous Drive cache name {filename}")
    return entries


def model_id(mode):
    if mode not in MODES:
        raise ValueError("Unknown model profile")
    return "colab-" + mode


def worker_config(mode, ctx_size, idle_minutes):
    profile = CATALOG[mode]
    if not 1024 <= ctx_size <= profile["ctx_size"]:
        raise ValueError("Context exceeds the configured limit")
    return {
        **profile, "model_alias": model_id(mode), "mode": mode, "ctx_size": ctx_size,
        "idle_minutes": idle_minutes, "quota_project": os.getenv("GOOGLE_CLOUD_PROJECT", ""),
    }


def drive_files(catalog):
    rows = {}
    for profile in catalog.values():
        for key in ("model_file", "mmproj_file", "mtp_file", "lora_file"):
            filename = profile.get(key)
            if filename:
                url = f"https://huggingface.co/{profile['hf_repo']}/resolve/main/{filename}"
                rows[filename] = (filename, url, profile["min_bytes"] if key == "model_file" else 1)
    return list(rows.values())


CATALOG = load_catalog()
CONTEXT_TARGETS = {key: row["ctx_size"] for key, row in CATALOG.items()}
