"""Configuration, XDG paths, credentials storage, and Colab GPU specifications."""

from __future__ import annotations

import json
import os
import stat
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

GIB = 1024 ** 3


@dataclass(frozen=True)
class GpuSpec:
    name: str
    usable_vram_gib: float
    normal_ram_gib: float
    high_ram_gib: float
    supports_high_mem: bool
    bandwidth: str
    cu_per_hour: str
    cu_rate_hourly: float = 0.0
    is_tpu: bool = False

    def ram_for(self, high_mem: bool) -> float:
        return self.high_ram_gib if (high_mem and self.supports_high_mem) else self.normal_ram_gib

    def vram_for(self, high_mem: bool) -> float:
        if self.name == "A100" and high_mem:
            return 78.0
        return self.usable_vram_gib

    def cu_rate_for(self, high_mem: bool) -> float:
        if self.name == "A100" and high_mem:
            return 14.0
        if self.name == "T4" and high_mem:
            return 2.5
        if self.name == "CPU" and high_mem:
            return 0.14
        return self.cu_rate_hourly


GPU_INFO: dict[str, GpuSpec] = {
    "CPU": GpuSpec("CPU", 0.0, 13.0, 51.0, True, "System RAM", "~0.07-0.14 CU/hr", 0.07),
    "T4": GpuSpec("T4", 14.2, 12.7, 51.0, True, "320 GB/s", "~1.1-3.0 CU/hr", 1.8),
    "L4": GpuSpec("L4", 22.5, 53.0, 53.0, False, "300 GB/s", "~3.0-4.8 CU/hr", 3.8),
    "A100": GpuSpec("A100", 38.5, 83.0, 167.0, True, "1.55-2.0 TB/s", "~9.6-15.0 CU/hr", 9.6),
    "G4": GpuSpec("G4", 93.0, 176.0, 176.0, False, "~1.7 TB/s", "~9.0-11.0 CU/hr", 10.0),
    "H100": GpuSpec("H100", 78.0, 200.0, 200.0, False, "3.35 TB/s", "~18.0+ CU/hr", 18.5),
    "V5E1": GpuSpec("V5E1", 16.0, 128.0, 128.0, False, "819 GB/s", "Dynamic TPU", 2.0, is_tpu=True),
    "V6E1": GpuSpec("V6E1", 32.0, 256.0, 256.0, False, "1,638 GB/s", "Dynamic TPU", 4.0, is_tpu=True),
}

# Ordered from cheapest/smallest to largest for automatic upgrade recommendations.
CUDA_GPU_UPGRADE_ORDER: list[tuple[str, bool, str]] = [
    ("T4", False, "T4 (16 GB VRAM)"),
    ("L4", False, "L4 (24 GB VRAM)"),
    ("A100", False, "A100 (40 GB VRAM)"),
    ("A100", True, "A100 High-RAM (80 GB VRAM)"),
    ("H100", False, "H100 (80 GB VRAM)"),
    ("G4", False, "G4 (96 GB VRAM)"),
]

ACCELERATOR_FALLBACK_ORDER: list[tuple[str, bool, str]] = [
    ("L4", False, "L4 (24 GB VRAM)"),
    ("A100", False, "A100 (40 GB VRAM)"),
    ("A100", True, "A100 High-RAM (80 GB VRAM)"),
    ("G4", False, "G4 (96 GB VRAM)"),
    ("H100", False, "H100 (80 GB VRAM)"),
    ("T4", False, "T4 (16 GB VRAM)"),
    ("T4", True, "T4 High-RAM (16 GB VRAM, 51 GB RAM)"),
    ("V6E1", False, "TPU v6e-1 (32 GB HBM · vLLM-TPU)"),
    ("V5E1", False, "TPU v5e-1 (16 GB HBM · vLLM-TPU)"),
    ("CPU", True, "CPU High-RAM (51 GB RAM · llama.cpp)"),
]


def get_config_dir() -> Path:
    override = os.environ.get("COLAB_API_HOME", "").strip()
    if override:
        return Path(override) / "config"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "colab-api"


def get_state_dir() -> Path:
    override = os.environ.get("COLAB_API_HOME", "").strip()
    if override:
        return Path(override) / "state"
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".local" / "state"
    return base / "colab-api"


def config_path() -> Path:
    return get_config_dir() / "config.toml"


def credentials_path() -> Path:
    return get_config_dir() / "credentials.json"


def models_path() -> Path:
    return get_config_dir() / "models.json"


def state_file_path() -> Path:
    return get_state_dir() / "state.json"


def lock_file_path() -> Path:
    return get_state_dir() / "lifecycle.lock"


def logs_dir() -> Path:
    return get_state_dir() / "logs"


DEFAULT_STRATA_TAG = "v0.2.33"
DEFAULT_STRATA_ASSET = "strata-q4-lite-0.1.83-linux-x86_64-cuda-cuda12.tar.gz"
_LEGACY_STRATA_DEFAULTS: frozenset[tuple[str, str]] = frozenset({
    ("v0.2.29", "strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz"),
})


@dataclass
class AppConfig:
    session: str = "model-api"
    gpu: str = "L4"
    high_mem: bool = False
    backend: str = "auto"
    model: str = "qwen4-35b-uncensored"
    ngram_url: str = ""
    ctx_size: int = 65536
    kv_cache: str = "q8_0"
    api_schema: str = "openai-chat"
    moe_offload: str = "auto"
    ngl: int = 99
    batch_size: int = 2048
    ubatch_size: int = 512
    parallel_slots: int = 4
    cache_reuse: int = 256
    flash_attn: str = "auto"
    draft_model_url: str = ""
    extra_backend_args: str = ""
    served_model_name: str = "auto"
    local_port: int = 8000
    tunnel_port: int = 18000
    idle_timeout: int = 900
    api_key: str = ""
    cors_origins: str = ""
    model_source: str = "hf"
    drive_model_dir: str = "/content/drive/MyDrive/colab-models"
    llama_cpp_tag: str = "b13171"
    llama_cpp_cuda: str = "12.8"
    strata_prebuilt_tag: str = DEFAULT_STRATA_TAG
    strata_prebuilt_asset: str = DEFAULT_STRATA_ASSET
    strata_ple_io: str = "mmap"
    strata_enable_draft: bool = True
    strata_enable_cvec: bool = False
    strata_kv_grow: bool = True
    strata_conv_cache_slots: int = 8
    sdcpp_prebuilt_url: str = "https://github.com/ikaanakkok/colab-api/releases/download/sdcpp-cuda-latest/sd-cli-linux-cuda-x64.tar.gz"
    colab_request_timeout: int = 60
    tpu_model: str = "auto"
    onboarded: bool = False


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _coerce_field(field_type: Any, raw: Any) -> Any:
    if field_type is bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            val = raw.strip().lower()
            if val in {"true", "1", "yes", "on"}:
                return True
            if val in {"false", "0", "no", "off"}:
                return False
            raise ValueError(f"Invalid boolean value: {raw!r}")
        return bool(raw)
    if field_type is int:
        return int(raw)
    return str(raw)


def load_config() -> AppConfig:
    path = config_path()
    if not path.exists():
        return AppConfig()
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    cfg = AppConfig()
    field_map = {f.name: f for f in fields(AppConfig)}
    for key, val in data.items():
        if key in field_map:
            ftype = bool if isinstance(getattr(cfg, key), bool) else (
                int if isinstance(getattr(cfg, key), int) else str
            )
            try:
                setattr(cfg, key, _coerce_field(ftype, val))
            except (ValueError, TypeError):
                pass
    if (cfg.strata_prebuilt_tag, cfg.strata_prebuilt_asset) in _LEGACY_STRATA_DEFAULTS:
        cfg.strata_prebuilt_tag = DEFAULT_STRATA_TAG
        cfg.strata_prebuilt_asset = DEFAULT_STRATA_ASSET
    return cfg


def save_config(cfg: AppConfig) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# colab-api configuration\n"]
    for key, val in asdict(cfg).items():
        lines.append(f"{key} = {_toml_value(val)}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def set_config_value(key: str, raw_value: str) -> AppConfig:
    cfg = load_config()
    if not hasattr(cfg, key):
        valid = ", ".join(f.name for f in fields(AppConfig))
        raise KeyError(f"Unknown config key '{key}'. Valid keys: {valid}")
    current = getattr(cfg, key)
    ftype = bool if isinstance(current, bool) else (int if isinstance(current, int) else str)
    coerced = _coerce_field(ftype, raw_value)
    if key == "gpu":
        coerced = str(coerced).upper()
        if coerced not in GPU_INFO:
            raise ValueError(f"Unknown GPU '{coerced}'. Valid: {', '.join(GPU_INFO)}")
    setattr(cfg, key, coerced)
    save_config(cfg)
    return cfg


def get_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cred = credentials_path()
    if not cred.exists():
        return ""
    try:
        data = json.loads(cred.read_text(encoding="utf-8"))
        return str(data.get("hf_token", "")).strip()
    except Exception:
        return ""


def set_hf_token(token: str) -> Path:
    cred = credentials_path()
    cred.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if cred.exists():
        try:
            payload = json.loads(cred.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    payload["hf_token"] = token.strip()
    cred.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(cred, stat.S_IRUSR | stat.S_IWUSR)
    return cred


def clear_hf_token() -> bool:
    cred = credentials_path()
    if not cred.exists():
        return False
    try:
        data = json.loads(cred.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    if "hf_token" not in data:
        return False
    data.pop("hf_token", None)
    if data:
        cred.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.chmod(cred, stat.S_IRUSR | stat.S_IWUSR)
    else:
        cred.unlink()
    return True
