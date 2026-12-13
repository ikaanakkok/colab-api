"""Built-in presets and user-saved models (~/.config/colab-api/models.json)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from colab_api.config import models_path


@dataclass
class ModelEntry:
    name: str
    url: str
    category: str = "llm"  # llm | image | music | video
    description: str = ""
    ngram_url: str = ""
    backend: str = "auto"
    gpu: str = ""
    # Optional multi-component media fields (e.g. GGUF diffusion + uncensored LLM encoder + VAE)
    llm_url: str = ""
    vae_url: str = ""
    preferred_quant: str = ""
    is_builtin: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


BUILTIN_PRESETS: list[ModelEntry] = [
    ModelEntry(
        name="qwen4-35b-uncensored",
        url="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        ngram_url="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        category="llm",
        description="Qwen4-35B-A3B Uncensored (MoE + 16-bit N-Gram, Strata/llama ready)",
        backend="auto",
        preferred_quant="IQ3_S",
        is_builtin=True,
        extra={
            "strata_cvec_repo": "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            "strata_cvec_file": "qwen4-35b-a3b-cvec-nht.gguf",
            "strata_draft_file": "dflash2-q4_0-sel4.pack",
            "strata_profile_file": "expert-profile-40x256.bin",
            "default_cvec": True,
        },
    ),
    ModelEntry(
        name="qwen4-35b-base",
        url="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        category="llm",
        description="Qwen4-35B-A3B Base (MoE + 16-bit N-Gram, pick any quant)",
        backend="llama",
        is_builtin=True,
    ),
    ModelEntry(
        name="dense-qwen25-coder-14b",
        url="https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF",
        category="llm",
        description="Qwen2.5-Coder-14B Instruct (Dense LLM, fits L4 easily)",
        backend="llama",
        is_builtin=True,
    ),
    ModelEntry(
        name="moe-qwen3-30b-a3b",
        url="https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF",
        category="llm",
        description="Qwen3-30B-A3B (MoE LLM, auto CPU-MoE offload on L4 / full on A100)",
        backend="llama",
        is_builtin=True,
    ),
    ModelEntry(
        name="qwen-image-2.1-turbo-uncensored",
        url="https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-GGUF",
        llm_url="https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF/blob/main/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf",
        vae_url="https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
        category="image",
        description="Qwen-Image 2.1 Turbo + Uncensored Qwen3-VL encoder (stable-diffusion.cpp CUDA)",
        backend="sdcpp",
        is_builtin=True,
    ),
    ModelEntry(
        name="music-ace-step",
        url="https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B",
        category="music",
        description="ACE-Step v1 3.5B music generation (fits T4/L4/A100)",
        backend="music",
        is_builtin=True,
    ),
    ModelEntry(
        name="video-wan21-1.3b",
        url="https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        category="video",
        description="Wan 2.1 1.3B Text-to-Video (fits L4/A100 with VAE tiling)",
        backend="video",
        is_builtin=True,
    ),
]


def sanitize_model_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("-")
    return cleaned or "custom-model"


def load_saved_models() -> list[ModelEntry]:
    path = models_path()
    if not path.exists():
        return []
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    result: list[ModelEntry] = []
    for item in items:
        if isinstance(item, dict) and item.get("name") and item.get("url"):
            result.append(
                ModelEntry(
                    name=str(item["name"]),
                    url=str(item["url"]),
                    category=str(item.get("category", "llm")),
                    description=str(item.get("description", "")),
                    ngram_url=str(item.get("ngram_url", "")),
                    backend=str(item.get("backend", "auto")),
                    gpu=str(item.get("gpu", "")),
                    llm_url=str(item.get("llm_url", "")),
                    vae_url=str(item.get("vae_url", "")),
                    preferred_quant=str(item.get("preferred_quant", "")),
                    is_builtin=False,
                    extra=dict(item.get("extra") or {}),
                )
            )
    return result


def save_saved_models(entries: list[ModelEntry]) -> Path:
    path = models_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for entry in entries:
        data = asdict(entry)
        data.pop("is_builtin", None)
        serializable.append(data)
    path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
    return path


def upsert_saved_model(entry: ModelEntry) -> Path:
    saved = [m for m in load_saved_models() if m.name != entry.name]
    saved.insert(0, entry)
    return save_saved_models(saved)


def remove_saved_model(name: str) -> bool:
    saved = load_saved_models()
    filtered = [m for m in saved if m.name != name]
    if len(filtered) == len(saved):
        return False
    save_saved_models(filtered)
    return True


def all_models() -> list[ModelEntry]:
    saved = load_saved_models()
    saved_names = {m.name for m in saved}
    builtins = [b for b in BUILTIN_PRESETS if b.name not in saved_names]
    return saved + builtins


def resolve_model_ref(ref: str) -> ModelEntry | None:
    target = ref.strip()
    if not target:
        return None
    for entry in all_models():
        if entry.name.lower() == target.lower():
            return entry
    return None
