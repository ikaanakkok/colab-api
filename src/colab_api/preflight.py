"""Zero-download preflight analyzer for Hugging Face LLM (Dense/MoE/N-Gram) and Media models."""

from __future__ import annotations

import json
import math
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from colab_api.config import CUDA_GPU_UPGRADE_ORDER, GIB, GPU_INFO, get_hf_token

HF_HOSTS = ("huggingface.co", "hf.co")
OVERHEAD_GIB = 1.5
SSD_SAFE_LIMIT_GIB = 95.0
QWEN4_OFFICIAL_NGRAM_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
QWEN4_OFFICIAL_NGRAM_BF16 = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"

KV_BYTES = {
    "f16": 2.0,
    "fp16": 2.0,
    "q8_0": 34 / 32,
    "int8": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
}
KV_MAP = {
    "int8": ("q8_0", "q8_0"),
    "q8_0": ("q8_0", "q8_0"),
    "fp16": ("f16", "f16"),
    "f16": ("f16", "f16"),
    "k8v4": ("q8_0", "q4_0"),
    "q4_0": ("q4_0", "q4_0"),
}

# Measured Qwen4 hybrid-attention KV bytes/token from Strata
QWEN4_STRATA_KV_BYTES = {
    "q8_0": 1056.0,
    "int8": 1056.0,
    "k8v4": 816.0,
    "q4_0": 528.0,
    "f16": 2112.0,
    "fp16": 2112.0,
}

SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
QUANT_PREFERENCE = [
    "Q4_K_M",
    "Q4_K_S",
    "IQ4_XS",
    "IQ4_NL",
    "Q4_K",
    "Q4_0",
    "IQ3_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q3_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "Q2_K",
    "IQ2_XS",
    "BF16",
    "F16",
]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def http_get(url: str, extra_headers: dict[str, str] | None = None, timeout: float = 30.0, token: str = "") -> bytes:
    """Follow redirects manually; never forward Authorization to non-HF CDN hosts."""
    tok = (token or get_hf_token()).strip()
    for _ in range(6):
        headers = dict(extra_headers or {})
        if tok and urllib.parse.urlparse(url).hostname in HF_HOSTS:
            headers["Authorization"] = f"Bearer {tok}"
        try:
            req = urllib.request.Request(url, headers=headers)
            return _OPENER.open(req, timeout=timeout).read()
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location")
            if exc.code in (301, 302, 303, 307, 308) and location:
                url = urllib.parse.urljoin(url, location)
                continue
            raise
    raise RuntimeError(f"Too many redirects: {url}")


@dataclass
class RepoInfo:
    repo: str
    rev: str
    pipeline_tag: str
    tags: list[str]
    files: dict[str, int]
    base_model: str = ""


@dataclass
class RepoAddon:
    kind: str  # "dflash" | "mtp" | "eagle" | "draft" | "mmproj" | "cvec" | "lora" | "expert_profile" | "chat_template"
    label: str
    file: str  # Relative path in repo ("" for embedded GGUF features like native MTP)
    repo: str
    rev: str = "main"
    size_gib: float = 0.0
    backend_hint: str = "both"  # "llama" | "strata" | "both"
    spec_type: str = ""  # "draft-dflash" | "draft-mtp" | "draft-eagle3" | "draft-simple" | "dflash2" | ""
    description: str = ""
    default_enabled: bool = False
    is_embedded: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class QuantOption:
    name: str
    first_file: str
    files: list[str]
    weights_gib: float
    ngram_file: str = ""
    ngram_gib: float = 0.0
    fit_status: str = "fits"  # fits | tight | too_large
    fit_note: str = ""
    recommended: bool = False


@dataclass
class ModelPlan:
    category: str  # llm | image | music | video
    engine: str  # llama | strata | tpu | sdcpp | diffusers | music | video
    repo: str
    rev: str
    name: str
    slug: str
    model_type: str  # dense | moe | dense+ngram | moe+ngram | image-gguf | image-diffusers | music | video
    arch: str = "unknown"
    attention_kind: str = "standard"  # standard | hybrid | swa | mla | qwen4
    files: list[str] = field(default_factory=list)
    first_file: str = ""
    weights_gib: float = 0.0
    ngram_repo: str = ""
    ngram_rev: str = "main"
    ngram_file: str = ""
    ngram_gib: float = 0.0
    # Secondary media files (e.g. sdcpp text encoder + vae)
    llm_repo: str = ""
    llm_rev: str = "main"
    llm_file: str = ""
    vae_repo: str = ""
    vae_rev: str = "main"
    vae_file: str = ""
    # Architecture details
    layers: int | None = None
    train_ctx: int | None = None
    expert_count: int = 0
    expert_used: int = 0
    kv_bytes_map: dict[str, float] = field(default_factory=dict)
    max_ctx_map: dict[str, int] = field(default_factory=dict)
    # Fit & offload
    gpu: str = "L4"
    high_mem: bool = False
    vram_gib: float = 22.5
    ram_gib: float = 53.0
    needed_vram_gib: float = 0.0
    fits_vram: bool = True
    fits_with_offload: bool = True
    recommended_gpu: str = ""
    recommended_high_mem: bool = False
    recommended_gpu_label: str = ""
    suggested_ngl: int = 99
    suggested_cpu_moe: str = "none"  # none | all | <int>
    use_cpu_offload: bool = False
    use_vae_tiling: bool = False
    infos: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    available_addons: list[RepoAddon] = field(default_factory=list)
    selected_addons: list[RepoAddon] = field(default_factory=list)


def parse_hf_url(raw: str) -> tuple[str, str, str | None] | None:
    """Parse HF file URL, HF repo URL, or `ORG/REPO` shorthand into (repo, rev, path|None)."""
    text = raw.strip()
    if not text:
        return None
    if not text.startswith(("http://", "https://")):
        # Allow `ORG/REPO` or `ORG/REPO/blob/main/file.gguf`
        if "/" in text and not text.startswith("/"):
            text = "https://huggingface.co/" + text.lstrip("/")
        else:
            return None
    parsed = urllib.parse.urlparse(text)
    if parsed.hostname not in HF_HOSTS:
        return None
    parts = [urllib.parse.unquote(p) for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    repo = f"{parts[0]}/{parts[1]}"
    if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
        return repo, parts[3], "/".join(parts[4:])
    if len(parts) == 2 or (len(parts) >= 3 and parts[2] == "tree"):
        rev = parts[3] if len(parts) >= 4 else "main"
        return repo, rev, None
    return None


def fetch_repo_info(repo: str, rev: str = "main", token: str = "") -> RepoInfo:
    api = f"https://huggingface.co/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}?blobs=true"
    try:
        raw = http_get(api, timeout=30.0, token=token)
        info = json.loads(raw)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise PermissionError(
                f"Repo '{repo}' is gated or private (HTTP {exc.code}). "
                "Request access on Hugging Face and run `colab-api auth hf`."
            ) from exc
        if exc.code == 404:
            raise FileNotFoundError(
                f"Repo or revision not found: {repo} @ {rev}. Check the URL."
            ) from exc
        raise RuntimeError(f"HF API error (HTTP {exc.code}) for {repo}") from exc

    files: dict[str, int] = {}
    for sibling in info.get("siblings", []):
        rname = sibling.get("rfilename")
        if not rname:
            continue
        size = sibling.get("size") or (sibling.get("lfs") or {}).get("size") or 0
        files[rname] = int(size)
    card = info.get("cardData") or {}
    bm = card.get("base_model") if isinstance(card, dict) else ""
    if isinstance(bm, list):
        bm = bm[0] if bm else ""
    return RepoInfo(
        repo=repo,
        rev=rev,
        pipeline_tag=str(info.get("pipeline_tag") or "").lower(),
        tags=[str(t).lower() for t in (info.get("tags") or [])],
        files=files,
        base_model=str(bm or "").strip(),
    )


def read_hf_config_json(repo: str, rev: str = "main", token: str = "") -> dict[str, Any] | None:
    """Fetch HF Transformers config.json and normalize into GGUF-like metadata for KV math."""
    url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/config.json"
    try:
        raw = http_get(url, timeout=15.0, token=token)
        cfg = json.loads(raw)
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = str(text_cfg.get("model_type") or cfg.get("model_type") or "llama").lower()
    meta: dict[str, Any] = {
        "general.architecture": arch,
        "general.name": repo.split("/")[-1],
    }
    if isinstance(text_cfg.get("num_hidden_layers"), int):
        meta[f"{arch}.block_count"] = text_cfg["num_hidden_layers"]
    if isinstance(text_cfg.get("num_attention_heads"), int):
        meta[f"{arch}.attention.head_count"] = text_cfg["num_attention_heads"]
    n_kv = text_cfg.get("num_key_value_heads", text_cfg.get("num_attention_heads"))
    if isinstance(n_kv, int):
        meta[f"{arch}.attention.head_count_kv"] = n_kv
    if isinstance(text_cfg.get("hidden_size"), int):
        meta[f"{arch}.embedding_length"] = text_cfg["hidden_size"]
    if isinstance(text_cfg.get("head_dim"), int):
        meta[f"{arch}.attention.key_length"] = text_cfg["head_dim"]
        meta[f"{arch}.attention.value_length"] = text_cfg["head_dim"]
    if isinstance(text_cfg.get("max_position_embeddings"), int):
        meta[f"{arch}.context_length"] = text_cfg["max_position_embeddings"]
    if isinstance(text_cfg.get("sliding_window"), int):
        meta[f"{arch}.attention.sliding_window"] = text_cfg["sliding_window"]
    if isinstance(text_cfg.get("kv_lora_rank"), int):
        meta[f"{arch}.attention.kv_lora_rank"] = text_cfg["kv_lora_rank"]
    if isinstance(text_cfg.get("qk_rope_head_dim"), int):
        meta[f"{arch}.attention.qk_rope_head_dim"] = text_cfg["qk_rope_head_dim"]
    if isinstance(text_cfg.get("full_attention_interval"), int):
        meta[f"{arch}.full_attention_interval"] = text_cfg["full_attention_interval"]
    experts = text_cfg.get("num_experts") or text_cfg.get("num_local_experts") or 0
    if isinstance(experts, int) and experts > 0:
        meta[f"{arch}.expert_count"] = experts
    if isinstance(text_cfg.get("num_experts_per_tok"), int):
        meta[f"{arch}.expert_used_count"] = text_cfg["num_experts_per_tok"]
    return meta


def _is_comfyui_repo(repo_info: RepoInfo) -> bool:
    if "model_index.json" in repo_info.files:
        return False
    tags = set(repo_info.tags)
    if "comfyui" in tags or "diffusion-single-file" in tags:
        return True
    return any(
        f.lower().startswith(("diffusion_models/", "unet/", "checkpoints/"))
        and f.lower().endswith(".safetensors")
        for f in repo_info.files
    )


def detect_category(repo_info: RepoInfo, explicit_type: str | None = None, file_path: str | None = None) -> tuple[str, str]:
    """Return (category, preferred_engine) from metadata, tags, and files."""
    if explicit_type and explicit_type != "auto":
        t = explicit_type.lower()
        if t == "image":
            has_gguf = any(f.lower().endswith(".gguf") for f in repo_info.files)
            if has_gguf:
                return "image", "sdcpp"
            return "image", ("comfyui" if _is_comfyui_repo(repo_info) else "diffusers")
        if t in {"music", "audio"}:
            return "music", "music"
        if t == "video":
            return "video", "video"
        if t == "llm":
            return "llm", "llama"

    tag = repo_info.pipeline_tag
    tags = set(repo_info.tags)
    rlower = repo_info.repo.lower()
    has_gguf = any(f.lower().endswith(".gguf") for f in repo_info.files)

    if tag in {"text-to-video", "image-to-video"} or any(
        k in tags or k in rlower for k in ("text-to-video", "wan2", "ltx-video", "cogvideox", "hunyuanvideo")
    ):
        return "video", "video"

    if (
        tag in {"text-to-audio", "text-to-music"}
        or "ace_step_transformer/config.json" in repo_info.files
        or "music_vocoder/config.json" in repo_info.files
        or any(k in tags or k in rlower for k in ("musicgen", "ace-step", "stable-audio", "diffrhythm", "text-to-audio"))
    ):
        return "music", "music"

    if tag in {"text-to-image", "image-to-image"} or any(
        k in tags or k in rlower
        for k in ("stable-diffusion.cpp", "qwen-image", "flux", "sdxl", "text-to-image", "diffusers")
    ):
        if has_gguf or "stable-diffusion.cpp" in tags or (file_path and file_path.lower().endswith(".gguf")):
            return "image", "sdcpp"
        if _is_comfyui_repo(repo_info):
            return "image", "comfyui"
        return "image", "diffusers"

    if file_path and file_path.lower().endswith(".gguf"):
        return "llm", "llama"
    if has_gguf:
        return "llm", "llama"
    if _is_comfyui_repo(repo_info):
        return "image", "comfyui"
    if "model_index.json" in repo_info.files:
        return "image", "diffusers"
    return "llm", "llama"


# ------------------------------------------------------------------ N-Gram (16-bit preferred)

def ngram_candidates(files: dict[str, int]) -> list[str]:
    return sorted(n for n in files if n.lower().endswith(".gguf") and "ngram" in n.lower())


def _ngram_precision_rank(filename: str) -> tuple[int, int]:
    """Higher tuple = more preferred. Always prioritize 16-bit (BF16 / F16 / FP16)."""
    low = filename.lower()
    if "bf16" in low or "bf--16" in low or "bf-16" in low:
        return (100, 0)
    if "f16" in low or "fp16" in low:
        return (95, 0)
    if "q8_0" in low or "q8" in low:
        return (70, 0)
    if "q6_k" in low:
        return (60, 0)
    if "q5" in low:
        return (50, 0)
    if "q4" in low or "iq4" in low:
        return (40, 0)
    if "iq3" in low or "q3" in low:
        return (30, 0)
    return (10, 0)


def pick_ngram_16bit(
    files: dict[str, int],
    repo: str,
    rev: str,
    ngram_url: str = "",
    token: str = "",
) -> tuple[str, str, str, int, list[str]] | None:
    """Return (repo, rev, path, size_bytes, notes) preferring 16-bit n-gram tables."""
    notes: list[str] = []
    if ngram_url:
        parsed = parse_hf_url(ngram_url)
        if not parsed or not parsed[2]:
            raise ValueError(f"Invalid N-Gram URL '{ngram_url}': expected a .gguf file URL.")
        n_repo, n_rev, n_path = parsed
        n_files = files if (n_repo, n_rev) == (repo, rev) else fetch_repo_info(n_repo, n_rev, token=token).files
        if n_path not in n_files:
            raise FileNotFoundError(f"N-Gram file '{n_path}' not found in {n_repo}.")
        return n_repo, n_rev, n_path, n_files[n_path], notes

    found = ngram_candidates(files)
    if found:
        chosen = max(found, key=lambda name: (_ngram_precision_rank(name)[0], files.get(name, 0)))
        rank = _ngram_precision_rank(chosen)[0]
        if rank >= 95:
            notes.append(f"Auto-selected 16-bit n-gram table: {chosen} ({files[chosen] / GIB:.1f} GiB)")
            return repo, rev, chosen, files[chosen], notes

    # If local repo has no 16-bit n-gram table and this is a Qwen4 repo, use official 16-bit BF16 n-gram
    if "qwen4" in repo.lower() and repo != QWEN4_OFFICIAL_NGRAM_REPO:
        try:
            official = fetch_repo_info(QWEN4_OFFICIAL_NGRAM_REPO, "main", token=token)
            if QWEN4_OFFICIAL_NGRAM_BF16 in official.files:
                sz = official.files[QWEN4_OFFICIAL_NGRAM_BF16]
                notes.append(
                    f"Auto-selected official 16-bit n-gram table from {QWEN4_OFFICIAL_NGRAM_REPO}: "
                    f"{QWEN4_OFFICIAL_NGRAM_BF16} ({sz / GIB:.1f} GiB)"
                )
                return QWEN4_OFFICIAL_NGRAM_REPO, "main", QWEN4_OFFICIAL_NGRAM_BF16, sz, notes
        except Exception:
            pass

    if not found:
        return None

    chosen = max(found, key=lambda name: (_ngram_precision_rank(name)[0], files.get(name, 0)))
    notes.append(
        f"No 16-bit n-gram found; auto-selected highest precision: {chosen} ({files[chosen] / GIB:.1f} GiB)"
    )
    return repo, rev, chosen, files[chosen], notes


# ------------------------------------------------------------------ Addon & Quantization Discovery

_QUANT_TOKEN_RE = re.compile(r"((?:UD-)?(?:IQ\d+_[A-Za-z0-9]+|Q\d+_[A-Za-z0-9_]+|BF16|F16|FP16))$", re.IGNORECASE)
_QUANT_SEGMENT_RE = re.compile(r"((?:UD-)?(?:IQ\d+_[A-Za-z0-9]+|Q\d+_[A-Za-z0-9_]+|BF16|F16|FP16))", re.IGNORECASE)

_SIDECAR_DIR_MAP: dict[str, str] = {
    "dflash": "dflash",
    "dflash2": "dflash",
    "mtp": "mtp",
    "eagle": "eagle",
    "eagle3": "eagle",
    "draft": "draft",
    "drafts": "draft",
    "speculative": "draft",
    "mmproj": "mmproj",
    "vision": "mmproj",
    "projector": "mmproj",
    "cvec": "cvec",
    "control-vector": "cvec",
    "control-vectors": "cvec",
    "control_vector": "cvec",
    "control_vectors": "cvec",
    "lora": "lora",
    "loras": "lora",
    "adapter": "lora",
    "adapters": "lora",
    "ngram": "ngram",
    "ngrams": "ngram",
    "imatrix": "imatrix",
}

_ADDON_SORT_ORDER = {
    "dflash": 0,
    "mtp": 1,
    "eagle": 2,
    "draft": 3,
    "mmproj": 4,
    "cvec": 5,
    "lora": 6,
    "expert_profile": 7,
    "chat_template": 8,
}

_VRAM_ADDON_KINDS = frozenset({"mmproj", "dflash", "eagle", "draft", "mtp"})


def _classify_sidecar_file(path: str) -> str | None:
    """Classify companion/sidecar files across flat or nested Hugging Face repo hierarchies."""
    low = path.strip("/").lower()
    if not low:
        return None
    parts = low.split("/")
    dirs = parts[:-1]
    base = parts[-1]

    if base.endswith(".pack") and "dflash" in low:
        return "dflash"
    if base.endswith(".bin") and ("expert-profile" in low or "expert_profile" in low):
        return "expert_profile"
    if base.endswith((".jinja", ".j2")):
        return "chat_template"

    if not base.endswith(".gguf"):
        return None

    for seg in dirs:
        if seg in _SIDECAR_DIR_MAP:
            return _SIDECAR_DIR_MAP[seg]

    if "mmproj" in base:
        return "mmproj"
    if "ngram" in base:
        return "ngram"
    if "imatrix" in base:
        return "imatrix"
    if "vocab" in base:
        return "vocab"

    stem = base[:-5]
    if re.search(r"(?:^|[-_.])(cvec|control[-_]vector[s]?)(?:[-_.]|$)", stem):
        return "cvec"
    if re.search(r"(?:^|[-_.])dflash2?(?:[-_.]|$)", stem):
        return "dflash"
    if re.search(r"(?:^|[-_.])eagle3?(?:[-_.]|$)", stem):
        return "eagle"
    if re.search(r"(?:^|[-_.])lora(?:[-_.]|$)", stem):
        return "lora"
    if base.startswith(("mtp-", "mtp_")) or re.search(r"[-_]mtp(?:[-_.]head)?\.gguf$", base):
        return "mtp"
    if base.startswith(("draft-", "draft_")) or re.search(r"[-_]draft(?:[-_.]|$)", stem):
        return "draft"
    return None


def _has_embedded_mtp(
    repo_info: RepoInfo,
    meta: dict[str, Any] | None = None,
    selected_files: list[str] | None = None,
) -> bool:
    if meta:
        for k, v in meta.items():
            kl = str(k).lower()
            if kl.endswith(".nextn_predict_layers") and isinstance(v, (int, float)) and v > 0:
                return True
            if (".mtp." in kl or kl.endswith(".mtp_layers") or kl == "mtp_layers") and v:
                return True
    haystacks = [repo_info.repo, *repo_info.tags, *(selected_files or [])]
    for item in haystacks:
        if re.search(r"(?<![a-z0-9])mtp(?![a-z0-9])", str(item), re.IGNORECASE):
            return True
    return False


def detect_repo_addons(
    repo_info: RepoInfo,
    *,
    meta: dict[str, Any] | None = None,
    selected_files: list[str] | None = None,
) -> list[RepoAddon]:
    """Detect optional speculative/multimodal/adapter addons in a HF repo (at any directory depth)."""
    selected_set = set(selected_files or [])
    addons: list[RepoAddon] = []

    for path in sorted(repo_info.files):
        if path in selected_set:
            continue
        kind = _classify_sidecar_file(path)
        if not kind or kind in {"ngram", "imatrix", "vocab"}:
            continue

        size_gib = (repo_info.files.get(path, 0) or 0) / GIB
        base = path.rsplit("/", 1)[-1]
        low = path.lower()

        if kind == "dflash":
            if base.lower().endswith(".pack"):
                addons.append(
                    RepoAddon(
                        kind="dflash",
                        label=f"DFlash2 Draft ({base})",
                        file=path,
                        repo=repo_info.repo,
                        rev=repo_info.rev,
                        size_gib=size_gib,
                        backend_hint="strata",
                        spec_type="dflash2",
                        description="Block-diffusion draft model for Strata speculative decoding",
                        default_enabled=True,
                    )
                )
            else:
                addons.append(
                    RepoAddon(
                        kind="dflash",
                        label=f"DFlash Draft ({base})",
                        file=path,
                        repo=repo_info.repo,
                        rev=repo_info.rev,
                        size_gib=size_gib,
                        backend_hint="llama",
                        spec_type="draft-dflash",
                        description="Block-diffusion draft model for llama.cpp (--spec-type draft-dflash)",
                        default_enabled=False,
                    )
                )
        elif kind == "mtp":
            addons.append(
                RepoAddon(
                    kind="mtp",
                    label=f"MTP Draft ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type="draft-mtp",
                    description="Multi-Token Prediction sidecar draft head (--spec-type draft-mtp)",
                    default_enabled=False,
                )
            )
        elif kind == "eagle":
            spec = "draft-eagle3" if "eagle3" in low else "draft-eagle"
            addons.append(
                RepoAddon(
                    kind="eagle",
                    label=f"EAGLE Draft ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type=spec,
                    description=f"EAGLE speculative decoding draft model (--spec-type {spec})",
                    default_enabled=False,
                )
            )
        elif kind == "draft":
            addons.append(
                RepoAddon(
                    kind="draft",
                    label=f"Draft Model ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type="draft-simple",
                    description="Standalone draft model for speculative decoding (-md)",
                    default_enabled=False,
                )
            )
        elif kind == "mmproj":
            addons.append(
                RepoAddon(
                    kind="mmproj",
                    label=f"Multimodal Projector ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type="",
                    description="Multimodal vision/audio projector (--mmproj)",
                    default_enabled=False,
                )
            )
        elif kind == "cvec":
            addons.append(
                RepoAddon(
                    kind="cvec",
                    label=f"Control Vector ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="both",
                    spec_type="",
                    description="Control vector for behavior steering (--control-vector-scaled)",
                    default_enabled=False,
                )
            )
        elif kind == "lora":
            addons.append(
                RepoAddon(
                    kind="lora",
                    label=f"LoRA Adapter ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type="",
                    description="LoRA adapter weights (--lora)",
                    default_enabled=False,
                )
            )
        elif kind == "expert_profile":
            addons.append(
                RepoAddon(
                    kind="expert_profile",
                    label=f"MoE Expert Profile ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="strata",
                    spec_type="",
                    description="Precomputed MoE expert routing profile for Strata",
                    default_enabled=True,
                )
            )
        elif kind == "chat_template":
            addons.append(
                RepoAddon(
                    kind="chat_template",
                    label=f"Chat Template ({base})",
                    file=path,
                    repo=repo_info.repo,
                    rev=repo_info.rev,
                    size_gib=size_gib,
                    backend_hint="llama",
                    spec_type="",
                    description="Custom Jinja chat template (--chat-template-file)",
                    default_enabled=False,
                )
            )

    has_file_mtp = any(a.kind == "mtp" for a in addons)
    meta_has_mtp = False
    if meta:
        for k, v in meta.items():
            kl = str(k).lower()
            if (kl.endswith(".nextn_predict_layers") and isinstance(v, (int, float)) and v > 0) or (
                (".mtp." in kl or kl.endswith(".mtp_layers") or kl == "mtp_layers") and v
            ):
                meta_has_mtp = True
                break

    if meta_has_mtp or (not has_file_mtp and _has_embedded_mtp(repo_info, meta=meta, selected_files=selected_files)):
        addons.append(
            RepoAddon(
                kind="mtp",
                label="MTP (Built-in Multi-Token Prediction)",
                file="",
                repo=repo_info.repo,
                rev=repo_info.rev,
                size_gib=0.0,
                backend_hint="llama",
                spec_type="draft-mtp",
                description="Enable native MTP speculative decoding heads in GGUF (--spec-type draft-mtp)",
                default_enabled=False,
                is_embedded=True,
            )
        )

    def _addon_sort_key(a: RepoAddon) -> tuple[int, int, str]:
        rank = _ADDON_SORT_ORDER.get(a.kind, 99)
        prec = -_ngram_precision_rank(a.file)[0] if a.kind == "mmproj" else 0
        return (rank, prec, a.file or a.label)

    addons.sort(key=_addon_sort_key)
    return addons


def apply_selected_addons(
    plan: ModelPlan,
    addons: list[RepoAddon],
    *,
    ctx_size: int = 65536,
    kv_cache: str = "q8_0",
) -> ModelPlan:
    """Attach selected addons to *plan* and adjust VRAM / max-context estimates."""
    plan.selected_addons = list(addons)
    if "_base_needed_vram_gib" not in plan.meta:
        plan.meta["_base_needed_vram_gib"] = plan.needed_vram_gib

    base_needed = float(plan.meta["_base_needed_vram_gib"])
    extra_vram_gib = sum(
        a.size_gib
        for a in addons
        if not a.is_embedded and a.kind in _VRAM_ADDON_KINDS and a.size_gib > 0
    )

    plan.needed_vram_gib = base_needed + extra_vram_gib
    if plan.vram_gib > 0:
        plan.fits_vram = plan.needed_vram_gib <= plan.vram_gib
        plan.use_cpu_offload = not plan.fits_vram

    if plan.meta and any(
        not str(k).startswith("_") and str(k) not in {"general.architecture", "general.name"}
        for k in plan.meta
    ):
        eff_weights = plan.weights_gib + extra_vram_gib
        for kv_opt in ("q8_0", "k8v4", "q4_0", "f16"):
            bpt, _ = kv_bytes_per_token(plan.meta, kv_opt, ctx_size=ctx_size)
            if bpt:
                plan.max_ctx_map[kv_opt] = max_context_for_kv(
                    plan.meta,
                    eff_weights,
                    plan.vram_gib,
                    kv_opt,
                    train_ctx=plan.train_ctx,
                )
    return plan


def _extract_quant_label(filename: str) -> str:
    base = filename.rsplit("/", 1)[-1]
    base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", base)
    base = re.sub(r"\.gguf$", "", base)
    # Match trailing quant pattern like Q4_K_M, IQ3_S, BF16, Q8_0, UD-Q4_K_XL
    m = _QUANT_TOKEN_RE.search(base)
    if m:
        return m.group(1)
    if "/" in filename:
        parent_parts = filename.split("/")[:-1]
        for seg in reversed(parent_parts):
            m_dir = _QUANT_TOKEN_RE.search(seg) or _QUANT_SEGMENT_RE.search(seg)
            if m_dir:
                return m_dir.group(1)
    return base


def list_quantizations(
    files: dict[str, int],
    gpu: str = "L4",
    high_mem: bool = False,
    repo: str = "",
    rev: str = "main",
    ngram_url: str = "",
    token: str = "",
) -> list[QuantOption]:
    """Group GGUF files (handling multi-part splits) and annotate fit against the selected GPU."""
    spec = GPU_INFO.get(gpu.upper(), GPU_INFO["L4"])
    vram = spec.vram_for(high_mem)
    ram = spec.ram_for(high_mem)

    all_ggufs = sorted(n for n in files if n.lower().endswith(".gguf"))
    candidates = [n for n in all_ggufs if _classify_sidecar_file(n) is None]
    if not candidates and all_ggufs:
        candidates = [
            n
            for n in all_ggufs
            if _classify_sidecar_file(n) not in {"mmproj", "ngram", "imatrix", "cvec", "vocab"}
        ]
    groups: dict[str, list[str]] = {}
    for name in candidates:
        m = SPLIT_RE.match(name)
        key = m.group(1) if m else name
        groups.setdefault(key, []).append(name)

    ngram_info = None
    if any(SPLIT_RE.match(n) and SPLIT_RE.match(n).group(3) == "00002" for n in candidates):
        try:
            ngram_info = pick_ngram_16bit(files, repo, rev, ngram_url=ngram_url, token=token) if repo else None
        except Exception:
            ngram_info = None

    options: list[QuantOption] = []
    for key, parts in sorted(groups.items()):
        parts_sorted = sorted(parts)
        first = parts_sorted[0]
        m = SPLIT_RE.match(first)
        if m:
            prefix, _, total = m.groups()
            expected = [f"{prefix}-{i:05d}-of-{total}.gguf" for i in range(1, int(total) + 1)]
            missing = [e for e in expected if e not in files]
            if missing and not (int(total) == 2 and missing == expected[-1:] and ngram_info is not None):
                continue
            actual_files = [e for e in expected if e in files]
        else:
            actual_files = parts_sorted

        weights_gib = sum(files.get(f, 0) for f in actual_files) / GIB
        ngram_file = ngram_info[2] if (ngram_info and m and int(m.group(3)) == 2) else ""
        ngram_gib = (ngram_info[3] / GIB) if ngram_file else 0.0
        if ngram_file and ngram_file in actual_files:
            weights_gib = max(0.0, weights_gib - ngram_gib)

        if vram == 0.0:
            fit_status = "tight" if weights_gib <= ram * 0.8 else "too_large"
            fit_note = "CPU RAM" if fit_status == "tight" else "Exceeds RAM"
        elif weights_gib + OVERHEAD_GIB + 1.5 <= vram:
            fit_status = "fits"
            fit_note = f"Fits on {spec.name}"
        elif weights_gib + OVERHEAD_GIB <= vram + ram * 0.6:
            fit_status = "tight"
            rec_gpu, _, rec_label = recommend_gpu(weights_gib + 4.0, spec.name, high_mem)
            fit_note = f"CPU offload / tight (better on {rec_gpu})" if rec_gpu else "Tight / CPU offload"
        else:
            fit_status = "too_large"
            rec_gpu, _, _ = recommend_gpu(weights_gib + 4.0, spec.name, high_mem)
            fit_note = f"Too large for {spec.name}" + (f" (needs {rec_gpu})" if rec_gpu else "")

        options.append(
            QuantOption(
                name=_extract_quant_label(first),
                first_file=first,
                files=actual_files,
                weights_gib=weights_gib,
                ngram_file=ngram_file,
                ngram_gib=ngram_gib,
                fit_status=fit_status,
                fit_note=fit_note,
            )
        )

    # Mark one recommended quant: prefer fitting quant matching QUANT_PREFERENCE, else smallest tight one.
    def _pref_score(opt: QuantOption) -> tuple[int, int, float]:
        status_rank = {"fits": 2, "tight": 1, "too_large": 0}[opt.fit_status]
        upper = opt.name.upper()
        pref_rank = 0
        for idx, pat in enumerate(QUANT_PREFERENCE):
            if pat in upper:
                pref_rank = len(QUANT_PREFERENCE) - idx
                break
        return (status_rank, pref_rank, -opt.weights_gib)

    if options:
        best = max(options, key=_pref_score)
        best.recommended = True
        options.sort(key=lambda o: (o.weights_gib, o.name))
    return options


# ------------------------------------------------------------------ GGUF Header Reader

class _ShortHeader(Exception):
    pass


class _GGUFReader:
    SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        if self.pos + size > len(self.data):
            raise _ShortHeader
        value = struct.unpack_from("<" + fmt, self.data, self.pos)[0]
        self.pos += size
        return value

    def string(self) -> str:
        length = self.take("Q")
        if self.pos + length > len(self.data):
            raise _ShortHeader
        text = self.data[self.pos : self.pos + length].decode("utf-8", "replace")
        self.pos += length
        return text

    def value(self, vtype: int, keep: bool = True) -> Any:
        if vtype in self.SCALAR:
            return self.take(self.SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype, count = self.take("I"), self.take("Q")
            items = [self.value(etype, keep) for _ in range(count)]
            return items if keep and count <= 512 else None
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_header(data: bytes) -> dict[str, Any]:
    reader = _GGUFReader(data)
    if data[:4] != b"GGUF":
        raise ValueError("Not a GGUF file")
    reader.pos = 4
    reader.take("I")  # version
    reader.take("Q")  # tensor count
    kv_count = reader.take("Q")
    meta: dict[str, Any] = {}
    for _ in range(kv_count):
        key = reader.string()
        vtype = reader.take("I")
        if key.startswith("tokenizer.") and "general.architecture" in meta:
            break
        meta[key] = reader.value(vtype, keep=not key.startswith("tokenizer."))
    return meta


def read_gguf_meta(repo: str, rev: str, first_file: str, token: str = "") -> dict[str, Any] | None:
    url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(first_file)}"
    for size in (1 << 20, 8 << 20, 48 << 20):
        try:
            chunk = http_get(url, {"Range": f"bytes=0-{size - 1}"}, timeout=60.0, token=token)
            return parse_gguf_header(chunk)
        except _ShortHeader:
            continue
        except Exception:
            return None
    return None


# ------------------------------------------------------------------ KV Cache & Fit Math

def classify_attention(meta: dict[str, Any]) -> str:
    arch = str(meta.get("general.architecture", "")).lower()
    if arch.startswith("qwen4"):
        return "qwen4"
    if meta.get(f"{arch}.attention.kv_lora_rank"):
        return "mla"
    if meta.get(f"{arch}.full_attention_interval") or meta.get(f"{arch}.ssm.state_size"):
        return "hybrid"
    n_kv = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(n_kv, list) and any(x == 0 for x in n_kv):
        return "hybrid"
    if meta.get(f"{arch}.attention.sliding_window"):
        return "swa"
    return "standard"


def kv_bytes_per_token(meta: dict[str, Any], kv_type: str, ctx_size: int = 65536) -> tuple[float | None, float]:
    """Return (linear_bytes_per_token, fixed_state_gib) accounting for Hybrid, SWA, MLA, and Qwen4."""
    arch = str(meta.get("general.architecture", "")).lower()
    kv_norm = kv_type.lower()
    if arch == "qwen4exp" and kv_norm in QWEN4_STRATA_KV_BYTES:
        return QWEN4_STRATA_KV_BYTES[kv_norm], 0.0

    layers = meta.get(f"{arch}.block_count")
    if not isinstance(layers, int) or layers <= 0:
        return None, 0.0

    k_type, v_type = KV_MAP.get(kv_norm, (kv_norm, kv_norm))
    k_b = KV_BYTES.get(k_type, 2.0)
    v_b = KV_BYTES.get(v_type, 2.0)

    # 1) MLA (DeepSeek-V2 / V3 / R1)
    kv_lora = meta.get(f"{arch}.attention.kv_lora_rank")
    qk_rope = meta.get(f"{arch}.attention.qk_rope_head_dim", 64)
    if isinstance(kv_lora, int) and kv_lora > 0:
        return float(layers * (kv_lora + int(qk_rope)) * k_b), 0.0

    heads = meta.get(f"{arch}.attention.head_count")
    n_kv = meta.get(f"{arch}.attention.head_count_kv", heads)
    if isinstance(heads, list):
        heads = max((h for h in heads if isinstance(h, int)), default=None)

    emb = meta.get(f"{arch}.embedding_length")
    k_dim = meta.get(f"{arch}.attention.key_length") or (emb // heads if emb and heads else None)
    v_dim = meta.get(f"{arch}.attention.value_length") or k_dim
    if not (k_dim and v_dim):
        return None, 0.0

    # 2) Per-layer KV head list (e.g. hybrid models where SSM/DeltaNet layers have 0 KV heads)
    if isinstance(n_kv, list):
        full_kv_sum = sum(x for x in n_kv if isinstance(x, int) and x > 0)
        if not full_kv_sum:
            return None, 0.0
        fixed_ssm_gib = 0.25 if any(x == 0 for x in n_kv) else 0.0
        return float(full_kv_sum * (k_dim * k_b + v_dim * v_b)), fixed_ssm_gib

    if not isinstance(n_kv, int) or n_kv <= 0:
        return None, 0.0

    # 3) Hybrid full_attention_interval (Qwen3.5 / Qwen4 / Jamba / etc.)
    interval = meta.get(f"{arch}.full_attention_interval")
    if isinstance(interval, int) and interval > 1:
        kv_layers = math.ceil(layers / interval)
        ssm_layers = layers - kv_layers
        # Approximate fixed recurrent / DeltaNet state per non-KV layer
        fixed_ssm_gib = (ssm_layers * 4 * 1024 * 1024) / GIB
        return float(kv_layers * n_kv * (k_dim * k_b + v_dim * v_b)), fixed_ssm_gib

    # 4) Sliding Window Attention (e.g. Gemma 2/3)
    swa_window = meta.get(f"{arch}.attention.sliding_window")
    if isinstance(swa_window, int) and swa_window > 0 and ctx_size > swa_window:
        # Gemma-style 1 global : 5 sliding window heuristic unless interval is given
        global_layers = max(1, math.ceil(layers / 6))
        swa_layers = layers - global_layers
        per_layer = n_kv * (k_dim * k_b + v_dim * v_b)
        fixed_swa_gib = (swa_layers * swa_window * per_layer) / GIB
        return float(global_layers * per_layer), fixed_swa_gib

    # 5) Standard GQA / MHA
    return float(layers * n_kv * (k_dim * k_b + v_dim * v_b)), 0.0


def max_context_for_kv(
    meta: dict[str, Any],
    weights_gib: float,
    vram_gib: float,
    kv_type: str,
    train_ctx: int | None = None,
) -> int:
    if vram_gib <= 0:
        return 32768
    per_tok, fixed_gib = kv_bytes_per_token(meta, kv_type, ctx_size=train_ctx or 131072)
    room_gib = vram_gib - weights_gib - OVERHEAD_GIB - fixed_gib
    if room_gib <= 0 or not per_tok:
        return 0
    raw_ctx = int((room_gib * GIB) / per_tok)
    rounded = max(2048, (raw_ctx // 1024) * 1024)
    if train_ctx and rounded > train_ctx:
        return train_ctx
    return rounded


def recommend_gpu(needed_gib: float, current_gpu: str = "L4", current_high_mem: bool = False) -> tuple[str, bool, str]:
    """Return (gpu_name, high_mem, human_label) for the smallest CUDA GPU fitting needed_gib."""
    for name, hm, label in CUDA_GPU_UPGRADE_ORDER:
        if name == current_gpu.upper() and hm == current_high_mem:
            continue
        spec = GPU_INFO[name]
        if needed_gib <= spec.vram_for(hm):
            return name, hm, label
    return "", False, ""


# ------------------------------------------------------------------ Unified Analyzer

def analyze_model(
    url_or_repo: str,
    *,
    gpu: str = "L4",
    high_mem: bool = False,
    ctx_size: int = 65536,
    kv_cache: str = "q8_0",
    ngram_url: str = "",
    llm_url: str = "",
    vae_url: str = "",
    explicit_type: str = "auto",
    preferred_file: str = "",
    token: str = "",
) -> ModelPlan:
    """Analyze any Hugging Face LLM or Media repository without downloading weights."""
    parsed = parse_hf_url(url_or_repo)
    if not parsed:
        return ModelPlan(
            category="llm",
            engine="llama",
            repo=url_or_repo,
            rev="main",
            name=url_or_repo,
            slug="invalid",
            model_type="unknown",
            errors=[
                f"Invalid Hugging Face URL '{url_or_repo}'. "
                "Pass a Hugging Face repo URL (https://huggingface.co/ORG/REPO) or .gguf file URL."
            ],
        )

    repo, rev, url_file = parsed
    chosen_file = preferred_file or url_file or ""
    repo_info = fetch_repo_info(repo, rev, token=token)
    category, detected_engine = detect_category(repo_info, explicit_type=explicit_type, file_path=chosen_file)

    spec = GPU_INFO.get(gpu.upper(), GPU_INFO["L4"])
    vram = spec.vram_for(high_mem)
    ram = spec.ram_for(high_mem)
    slug = repo.replace("/", "__") + ("" if rev == "main" else "@" + re.sub(r"[^A-Za-z0-9._-]", "_", rev))

    if spec.is_tpu:
        if category == "llm":
            return _analyze_llm_tpu(
                repo_info,
                chosen_file=chosen_file,
                ngram_url=ngram_url,
                slug=slug,
                spec_name=spec.name,
                vram=vram,
                ram=ram,
                ctx_size=ctx_size,
                kv_cache=kv_cache,
                token=token,
            )
        return ModelPlan(
            category=category,
            engine=detected_engine,
            repo=repo_info.repo,
            rev=repo_info.rev,
            name=repo_info.repo.split("/")[-1],
            slug=slug,
            model_type=category,
            gpu=spec.name,
            high_mem=False,
            vram_gib=vram,
            ram_gib=ram,
            fits_vram=False,
            fits_with_offload=False,
            recommended_gpu="L4",
            recommended_high_mem=False,
            recommended_gpu_label="L4 (24 GB VRAM)",
            errors=[
                f"TPU ({spec.name}) only supports LLM models (vLLM-TPU), not {category} models. "
                "Choose a CUDA GPU (L4, A100, G4, H100, T4)."
            ],
        )

    if category in {"music", "video"} or (category == "image" and detected_engine == "diffusers"):
        return _analyze_media_diffusers(
            repo_info,
            category=category,
            engine=detected_engine,
            slug=slug,
            spec_name=spec.name,
            high_mem=high_mem,
            vram=vram,
            ram=ram,
        )

    if detected_engine == "comfyui":
        return _analyze_media_comfyui(
            repo_info,
            category=category,
            chosen_file=chosen_file,
            llm_url=llm_url,
            vae_url=vae_url,
            slug=slug,
            spec_name=spec.name,
            high_mem=high_mem,
            vram=vram,
            ram=ram,
            token=token,
        )

    if category == "image" and detected_engine == "sdcpp":
        return _analyze_image_sdcpp(
            repo_info,
            chosen_file=chosen_file,
            llm_url=llm_url,
            vae_url=vae_url,
            slug=slug,
            spec_name=spec.name,
            high_mem=high_mem,
            vram=vram,
            ram=ram,
            token=token,
        )

    return _analyze_llm_gguf(
        repo_info,
        chosen_file=chosen_file,
        ngram_url=ngram_url,
        slug=slug,
        spec_name=spec.name,
        high_mem=high_mem,
        vram=vram,
        ram=ram,
        ctx_size=ctx_size,
        kv_cache=kv_cache,
        token=token,
    )


def _analyze_llm_tpu(
    repo_info: RepoInfo,
    *,
    chosen_file: str,
    ngram_url: str,
    slug: str,
    spec_name: str,
    vram: float,
    ram: float,
    ctx_size: int,
    kv_cache: str,
    token: str,
) -> ModelPlan:
    files = repo_info.files
    has_gguf = any(f.lower().endswith(".gguf") for f in files)
    has_safetensors = any(f.lower().endswith(".safetensors") for f in files)
    is_safetensors_hf = has_safetensors and ("config.json" in files) and not has_gguf

    if is_safetensors_hf:
        st_bytes = sum(s for f, s in files.items() if f.lower().endswith(".safetensors"))
        weights_gib = st_bytes / GIB if st_bytes else 0.0
        meta = read_hf_config_json(repo_info.repo, repo_info.rev, token=token) or {}
        arch = str(meta.get("general.architecture") or "transformers")
        layers = meta.get(f"{arch}.block_count") if isinstance(meta.get(f"{arch}.block_count"), int) else None
        train_ctx = meta.get(f"{arch}.context_length") if isinstance(meta.get(f"{arch}.context_length"), int) else None
        expert_count = int(meta.get(f"{arch}.expert_count") or 0)
        expert_used = int(meta.get(f"{arch}.expert_used_count") or 0)
        is_moe = expert_count > 1
        attn_kind = classify_attention(meta) if meta else "standard"

        kv_bytes_map: dict[str, float] = {}
        max_ctx_map: dict[str, int] = {}
        for kv_opt in ("f16", "q8_0"):
            bpt, _ = kv_bytes_per_token(meta, kv_opt, ctx_size=ctx_size)
            if bpt:
                kv_bytes_map[kv_opt] = bpt
                max_ctx_map[kv_opt] = max_context_for_kv(meta, weights_gib, vram, kv_opt, train_ctx=train_ctx)

        eff_kv_key = "q8_0" if kv_cache.lower() in {"fp8", "q8_0", "int8", "k8v4", "q4_0"} else "f16"
        per_tok, fixed_state_gib = kv_bytes_per_token(meta, eff_kv_key, ctx_size=ctx_size)
        kv_gib = ((per_tok * ctx_size) / GIB) + fixed_state_gib if per_tok else 0.0
        needed_vram = weights_gib + kv_gib + OVERHEAD_GIB
        fits_vram = weights_gib > 0 and needed_vram <= vram

        warnings: list[str] = []
        rec_gpu, rec_hm, rec_label = "", False, ""
        if weights_gib > 0 and not fits_vram:
            rec_gpu, rec_hm, rec_label = recommend_gpu(needed_vram, spec_name, False)
            warnings.append(
                f"{repo_info.repo} (~{needed_vram:.1f} GiB) may exceed {spec_name} TPU HBM ({vram:.1f} GiB). "
                + (f"Consider {rec_label} or reduce context / use fp8 KV cache." if rec_label else "Reduce context or use fp8 KV cache.")
            )
        if train_ctx and ctx_size > train_ctx:
            warnings.append(f"Requested CTX={ctx_size} exceeds model training context ({train_ctx}).")

        return ModelPlan(
            category="llm",
            engine="tpu",
            repo=repo_info.repo,
            rev=repo_info.rev,
            name=repo_info.repo.split("/")[-1],
            slug=slug,
            model_type="moe" if is_moe else "dense",
            arch=arch,
            attention_kind=attn_kind,
            weights_gib=weights_gib,
            layers=layers,
            train_ctx=train_ctx,
            expert_count=expert_count,
            expert_used=expert_used,
            kv_bytes_map=kv_bytes_map,
            max_ctx_map=max_ctx_map,
            gpu=spec_name,
            high_mem=False,
            vram_gib=vram,
            ram_gib=ram,
            needed_vram_gib=needed_vram,
            fits_vram=fits_vram,
            fits_with_offload=True,
            recommended_gpu=rec_gpu,
            recommended_high_mem=rec_hm,
            recommended_gpu_label=rec_label,
            infos=[f"vLLM-TPU will serve your Hugging Face safetensors model directly: {repo_info.repo}"],
            warnings=warnings,
            meta={"tpu_model_id": repo_info.repo},
        )

    # GGUF repo on TPU VM: analyze the user's exact GGUF model on TPU VM CPU RAM (llama.cpp, NGL=0)
    plan = _analyze_llm_gguf(
        repo_info,
        chosen_file=chosen_file,
        ngram_url=ngram_url,
        slug=slug,
        spec_name=spec_name,
        high_mem=False,
        vram=0.0,
        ram=ram,
        ctx_size=ctx_size,
        kv_cache=kv_cache,
        token=token,
    )
    plan.gpu = spec_name
    plan.vram_gib = vram
    plan.engine = "llama"
    plan.suggested_ngl = 0
    plan.suggested_cpu_moe = "none"
    if plan.meta:
        ram_budget = max(8.0, ram * 0.8)
        for kv_opt in ("q8_0", "k8v4", "q4_0", "f16"):
            if kv_opt in plan.kv_bytes_map:
                plan.max_ctx_map[kv_opt] = max_context_for_kv(
                    plan.meta,
                    plan.weights_gib,
                    ram_budget,
                    kv_opt,
                    train_ctx=plan.train_ctx,
                )
    plan.warnings = [w for w in plan.warnings if "usable)" not in w]
    candidate = repo_info.base_model.strip()
    if candidate and "/" in candidate and "gguf" not in candidate.lower():
        plan.meta["tpu_safetensors_candidate"] = candidate
        plan.infos.append(
            f"This repo contains GGUF weights. On {spec_name}, your exact GGUF can run via llama.cpp on TPU VM RAM "
            f"({ram:.0f} GiB, NGL=0), or you can use its safetensors base model ({candidate}) via vLLM-TPU."
        )
    else:
        plan.infos.append(
            f"This repo contains GGUF weights; running your exact model via llama.cpp on {spec_name} TPU VM RAM "
            f"({ram:.0f} GiB, NGL=0)."
        )
    return plan


def _analyze_llm_gguf(
    repo_info: RepoInfo,
    *,
    chosen_file: str,
    ngram_url: str,
    slug: str,
    spec_name: str,
    high_mem: bool,
    vram: float,
    ram: float,
    ctx_size: int,
    kv_cache: str,
    token: str,
) -> ModelPlan:
    files = repo_info.files
    quants = list_quantizations(
        files,
        gpu=spec_name,
        high_mem=high_mem,
        repo=repo_info.repo,
        rev=repo_info.rev,
        ngram_url=ngram_url,
        token=token,
    )
    if not quants:
        return ModelPlan(
            category="llm",
            engine="llama",
            repo=repo_info.repo,
            rev=repo_info.rev,
            name=repo_info.repo.split("/")[-1],
            slug=slug,
            model_type="unknown",
            errors=[f"No runnable .gguf files found in {repo_info.repo}."],
        )

    selected_quant: QuantOption | None = None
    if chosen_file:
        if chosen_file not in files:
            return ModelPlan(
                category="llm",
                engine="llama",
                repo=repo_info.repo,
                rev=repo_info.rev,
                name=repo_info.repo.split("/")[-1],
                slug=slug,
                model_type="unknown",
                errors=[f"File '{chosen_file}' was not found in {repo_info.repo}."],
            )
        for q in quants:
            if chosen_file in q.files or chosen_file == q.first_file:
                selected_quant = q
                break
        if selected_quant is None:
            selected_quant = QuantOption(
                name=_extract_quant_label(chosen_file),
                first_file=chosen_file,
                files=[chosen_file],
                weights_gib=files[chosen_file] / GIB,
            )
    else:
        selected_quant = next((q for q in quants if q.recommended), quants[0])

    # Resolve 16-bit n-gram if split 2/2 or explicit ngram_url
    ngram_repo, ngram_rev, ngram_file, ngram_gib = "", "main", "", 0.0
    infos: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    m = SPLIT_RE.match(selected_quant.first_file)
    needs_ngram = bool(ngram_url) or (m is not None and int(m.group(3)) == 2 and len(selected_quant.files) == 1)
    if needs_ngram or (m is not None and int(m.group(3)) == 2 and any("ngram" in f.lower() for f in files)):
        try:
            ng = pick_ngram_16bit(files, repo_info.repo, repo_info.rev, ngram_url=ngram_url, token=token)
        except Exception as exc:
            ng = None
            errors.append(str(exc))
        if ng:
            ngram_repo, ngram_rev, ngram_file, ng_bytes, ng_notes = ng
            ngram_gib = ng_bytes / GIB
            infos.extend(ng_notes)
            if len(selected_quant.files) == 2:
                # 2/2 shard is the n-gram table; avoid double-counting its weight in VRAM
                second = selected_quant.files[1]
                if "ngram" in second.lower():
                    selected_quant.weights_gib = files[selected_quant.files[0]] / GIB
                    selected_quant.files = selected_quant.files[:1]

    meta = read_gguf_meta(repo_info.repo, repo_info.rev, selected_quant.first_file, token=token) or {}
    arch = str(meta.get("general.architecture", "unknown"))
    # If Qwen4 2-part split had both parts in main files without explicit ngram folder
    if not ngram_file and len(selected_quant.files) == 2 and arch.lower().startswith("qwen4"):
        second = selected_quant.files[1]
        ngram_repo, ngram_rev, ngram_file = repo_info.repo, repo_info.rev, second
        ngram_gib = files[second] / GIB
        selected_quant.files = selected_quant.files[:1]
        selected_quant.weights_gib = files[selected_quant.files[0]] / GIB

    weights_gib = selected_quant.weights_gib
    label = str(meta.get("general.name") or repo_info.repo.split("/")[-1])
    layers = meta.get(f"{arch}.block_count") if isinstance(meta.get(f"{arch}.block_count"), int) else None
    train_ctx = meta.get(f"{arch}.context_length") if isinstance(meta.get(f"{arch}.context_length"), int) else None
    expert_count = int(meta.get(f"{arch}.expert_count") or 0)
    expert_used = int(meta.get(f"{arch}.expert_used_count") or 0)
    is_moe = expert_count > 1
    has_ngram = bool(ngram_file)

    if is_moe and has_ngram:
        model_type = "moe+ngram"
    elif is_moe:
        model_type = "moe"
    elif has_ngram:
        model_type = "dense+ngram"
    else:
        model_type = "dense"

    attn_kind = classify_attention(meta)
    kv_bytes_map: dict[str, float] = {}
    max_ctx_map: dict[str, int] = {}
    for kv_opt in ("q8_0", "k8v4", "q4_0", "f16"):
        bpt, _ = kv_bytes_per_token(meta, kv_opt, ctx_size=ctx_size)
        if bpt:
            kv_bytes_map[kv_opt] = bpt
            max_ctx_map[kv_opt] = max_context_for_kv(meta, weights_gib, vram, kv_opt, train_ctx=train_ctx)

    per_tok, fixed_state_gib = kv_bytes_per_token(meta, kv_cache, ctx_size=ctx_size)
    if per_tok is None and arch.lower().startswith("qwen4"):
        per_tok = QWEN4_STRATA_KV_BYTES.get(kv_cache.lower(), 1056.0)
    kv_gib = ((per_tok * ctx_size) / GIB) + fixed_state_gib if per_tok else 0.0
    needed_vram = weights_gib + kv_gib + OVERHEAD_GIB

    total_disk_gib = weights_gib + ngram_gib
    if total_disk_gib > SSD_SAFE_LIMIT_GIB:
        warnings.append(
            f"Total download size is {total_disk_gib:.1f} GiB; Colab local SSD typically has ~95-110 GiB free."
        )
    if ngram_gib > ram * 0.85:
        warnings.append(
            f"16-bit N-Gram table ({ngram_gib:.1f} GiB) is large for {spec_name} system RAM ({ram:.0f} GiB); "
            "mmap will be used automatically."
        )

    fits_vram = vram > 0 and needed_vram <= vram
    fits_with_offload = weights_gib + kv_gib <= vram + ram * 0.8
    if not fits_with_offload:
        errors.append(
            f"Model ({weights_gib:.1f} GiB) exceeds {spec_name} VRAM ({vram:.1f} GiB) + RAM ({ram:.0f} GiB). "
            "Choose a smaller quantization or a larger GPU."
        )

    suggested_ngl = 99
    suggested_cpu_moe = "none"
    rec_gpu, rec_hm, rec_label = "", False, ""
    if not fits_vram and fits_with_offload:
        rec_gpu, rec_hm, rec_label = recommend_gpu(needed_vram, spec_name, high_mem)
        if is_moe and layers:
            # Keep attention/shared layers in VRAM, offload a fraction of routed experts to RAM.
            avail_for_weights = max(1.0, vram - kv_gib - OVERHEAD_GIB)
            gpu_ratio = min(0.95, avail_for_weights / max(0.1, weights_gib))
            cpu_layers = max(1, min(layers, math.ceil(layers * (1.0 - gpu_ratio))))
            suggested_cpu_moe = "all" if cpu_layers >= layers else str(cpu_layers)
            warnings.append(
                f"This model may not fit fully in {spec_name} VRAM (~{needed_vram:.1f} GiB needed, ~{vram:.1f} GiB usable). "
                f"It will offload MoE experts (--n-cpu-moe {suggested_cpu_moe}) to CPU RAM and may run slower."
            )
        else:
            if layers and vram > 0:
                frac = max(0.0, (vram - OVERHEAD_GIB) / max(0.1, weights_gib + kv_gib))
                suggested_ngl = max(1, int(frac * (layers + 1)))
            elif vram == 0:
                suggested_ngl = 0
            warnings.append(
                f"This model may not fit fully in {spec_name} VRAM (~{needed_vram:.1f} GiB needed, ~{vram:.1f} GiB usable). "
                "It will offload layers to CPU RAM and may run slower."
            )

    if train_ctx and ctx_size > train_ctx:
        warnings.append(f"Requested CTX={ctx_size} exceeds model training context ({train_ctx}).")

    available_addons = detect_repo_addons(repo_info, meta=meta, selected_files=selected_quant.files)
    if available_addons:
        kinds_summary = ", ".join(dict.fromkeys(a.kind for a in available_addons))
        infos.append(f"Detected optional repo addons: {kinds_summary}")

    engine = "strata" if arch.lower().startswith("qwen4") and spec_name in {"L4", "A100", "G4", "H100"} else "llama"
    return ModelPlan(
        category="llm",
        engine=engine,
        repo=repo_info.repo,
        rev=repo_info.rev,
        name=label,
        slug=slug,
        model_type=model_type,
        arch=arch,
        attention_kind=attn_kind,
        files=selected_quant.files,
        first_file=selected_quant.first_file,
        weights_gib=weights_gib,
        ngram_repo=ngram_repo,
        ngram_rev=ngram_rev,
        ngram_file=ngram_file,
        ngram_gib=ngram_gib,
        layers=layers,
        train_ctx=train_ctx,
        expert_count=expert_count,
        expert_used=expert_used,
        kv_bytes_map=kv_bytes_map,
        max_ctx_map=max_ctx_map,
        gpu=spec_name,
        high_mem=high_mem,
        vram_gib=vram,
        ram_gib=ram,
        needed_vram_gib=needed_vram,
        fits_vram=fits_vram,
        fits_with_offload=fits_with_offload,
        recommended_gpu=rec_gpu,
        recommended_high_mem=rec_hm,
        recommended_gpu_label=rec_label,
        suggested_ngl=suggested_ngl,
        suggested_cpu_moe=suggested_cpu_moe,
        use_cpu_offload=not fits_vram,
        infos=infos,
        warnings=warnings,
        errors=errors,
        meta=meta,
        available_addons=available_addons,
    )


def _analyze_image_sdcpp(
    repo_info: RepoInfo,
    *,
    chosen_file: str,
    llm_url: str,
    vae_url: str,
    slug: str,
    spec_name: str,
    high_mem: bool,
    vram: float,
    ram: float,
    token: str,
) -> ModelPlan:
    files = repo_info.files
    quants = list_quantizations(files, gpu=spec_name, high_mem=high_mem, repo=repo_info.repo, rev=repo_info.rev, token=token)
    selected = None
    if chosen_file and chosen_file in files:
        selected = next((q for q in quants if q.first_file == chosen_file), None)
    if selected is None and quants:
        selected = next((q for q in quants if q.recommended), quants[0])

    # Auto-detect VAE inside the same repo
    vae_file = next((f for f in sorted(files) if "vae" in f.lower() and f.lower().endswith((".safetensors", ".gguf"))), "")
    llm_repo, llm_rev, llm_file = "", "main", ""
    llm_gib = 0.0
    if llm_url:
        parsed_llm = parse_hf_url(llm_url)
        if parsed_llm and parsed_llm[2]:
            llm_repo, llm_rev, llm_file = parsed_llm[0], parsed_llm[1], parsed_llm[2]
            try:
                l_info = fetch_repo_info(llm_repo, llm_rev, token=token)
                llm_gib = l_info.files.get(llm_file, 0) / GIB
            except Exception:
                llm_gib = 5.0

    # If user pasted an encoder-only GGUF repo like AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF,
    # auto-pair with the Turbo denoiser repo if no denoiser exists in the repo.
    repo_to_use = repo_info.repo
    rev_to_use = repo_info.rev
    if "text-encoder" in repo_info.tags and "uncensored" in repo_info.repo.lower() and not llm_file:
        llm_repo, llm_rev = repo_info.repo, repo_info.rev
        llm_file = selected.first_file if selected else ""
        llm_gib = selected.weights_gib if selected else 5.0
        base_denoiser_repo = "AtomicChat/Qwen-Image-2.1-Turbo-GGUF"
        try:
            denoiser_info = fetch_repo_info(base_denoiser_repo, "main", token=token)
            d_quants = list_quantizations(denoiser_info.files, gpu=spec_name, high_mem=high_mem)
            if d_quants:
                selected = next((q for q in d_quants if q.recommended), d_quants[0])
                repo_to_use = base_denoiser_repo
                rev_to_use = "main"
                vae_file = next(
                    (f for f in sorted(denoiser_info.files) if "vae" in f.lower() and f.lower().endswith(".safetensors")),
                    vae_file,
                )
        except Exception:
            pass

    if not llm_file and "qwen-image-2.1" in repo_to_use.lower():
        llm_repo = "AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
        llm_rev = "main"
        llm_file = "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
        try:
            l_info = fetch_repo_info(llm_repo, llm_rev, token=token)
            llm_gib = l_info.files.get(llm_file, 0) / GIB or 4.92
        except Exception:
            llm_gib = 4.92

    if vae_url:
        p_vae = parse_hf_url(vae_url)
        if p_vae and p_vae[2]:
            vae_repo, vae_rev, vae_file = p_vae[0], p_vae[1], p_vae[2]
    elif vae_file:
        vae_repo, vae_rev = repo_to_use, rev_to_use
    elif "qwen-image-2.1" in repo_to_use.lower():
        vae_repo, vae_rev, vae_file = "Comfy-Org/Qwen-Image-2.1", "main", "vae/qwen_image_2.1_vae_bf16.safetensors"
    else:
        vae_repo, vae_rev = "", "main"

    weights_gib = (selected.weights_gib if selected else 0.0) + llm_gib + 0.5
    needed_vram = weights_gib + 2.5
    fits_vram = vram > 0 and needed_vram <= vram
    fits_with_offload = vram > 0 and (selected.weights_gib if selected else weights_gib) + 2.5 <= vram + ram * 0.5
    warnings: list[str] = []
    rec_gpu, rec_hm, rec_label = "", False, ""
    if not fits_vram:
        rec_gpu, rec_hm, rec_label = recommend_gpu(needed_vram, spec_name, high_mem)
        warnings.append(
            f"This image model (~{needed_vram:.1f} GiB peak) may not fit fully in {spec_name} VRAM ({vram:.1f} GiB). "
            "CPU offload (--offload-to-cpu) will be enabled and generation may be slower."
        )

    return ModelPlan(
        category="image",
        engine="sdcpp",
        repo=repo_to_use,
        rev=rev_to_use,
        name=repo_info.repo.split("/")[-1],
        slug=slug,
        model_type="image-gguf",
        arch="stable-diffusion.cpp",
        files=selected.files if selected else [],
        first_file=selected.first_file if selected else "",
        weights_gib=weights_gib,
        llm_repo=llm_repo,
        llm_rev=llm_rev,
        llm_file=llm_file,
        vae_repo=vae_repo,
        vae_rev=vae_rev,
        vae_file=vae_file,
        gpu=spec_name,
        high_mem=high_mem,
        vram_gib=vram,
        ram_gib=ram,
        needed_vram_gib=needed_vram,
        fits_vram=fits_vram,
        fits_with_offload=fits_with_offload,
        recommended_gpu=rec_gpu,
        recommended_high_mem=rec_hm,
        recommended_gpu_label=rec_label,
        use_cpu_offload=not fits_vram,
        warnings=warnings,
    )


def _pick_comfy_component(
    candidates: list[str],
    files: dict[str, int],
    *,
    spec_name: str,
    budget_gib: float,
    explicit_file: str = "",
) -> str:
    """Pick the single best-fitting safetensors variant for a ComfyUI role."""
    if not candidates:
        return ""
    if explicit_file and explicit_file in candidates:
        return explicit_file

    gpu_u = spec_name.upper()
    is_blackwell = gpu_u == "G4"
    supports_fp8 = gpu_u in {"L4", "H100", "G4"}

    pool = list(candidates)
    if not is_blackwell:
        non_nvfp4 = [f for f in pool if "nvfp4" not in f.lower()]
        if non_nvfp4:
            pool = non_nvfp4
    if not supports_fp8:
        no_fp8 = [f for f in pool if "w4a8" not in f.lower() and "fp8" not in f.lower()]
        if no_fp8:
            pool = no_fp8

    def _precision_score(fname: str) -> int:
        low = fname.lower()
        if "bf16" in low or "fp16" in low or "f16" in low:
            return 90
        if "int8" in low:
            return 80
        if "fp8" in low:
            return 75
        if "nvfp4" in low:
            return 72 if is_blackwell else 20
        if "w4a8" in low:
            return 70 if supports_fp8 else 25
        if "q8" in low:
            return 65
        if "q4" in low or "gptq" in low or "awq" in low:
            return 50
        return 60

    fitting = [f for f in pool if (files.get(f, 0) / GIB) <= max(1.0, budget_gib)]
    if fitting:
        return max(fitting, key=lambda f: (_precision_score(f), files.get(f, 0)))
    return min(pool, key=lambda f: (files.get(f, 0) or float("inf"), -_precision_score(f)))


def _analyze_media_comfyui(
    repo_info: RepoInfo,
    *,
    category: str,
    chosen_file: str,
    llm_url: str,
    vae_url: str,
    slug: str,
    spec_name: str,
    high_mem: bool,
    vram: float,
    ram: float,
    token: str,
) -> ModelPlan:
    """Analyze a ComfyUI split-component repository (diffusion_models / text_encoders / vae)."""
    files = repo_info.files
    st_files = sorted(f for f in files if f.lower().endswith(".safetensors"))

    diff_candidates = [f for f in st_files if f.lower().startswith(("diffusion_models/", "unet/"))]
    if not diff_candidates:
        diff_candidates = [f for f in st_files if f.lower().startswith("checkpoints/")]
    if not diff_candidates:
        diff_candidates = [
            f
            for f in st_files
            if not f.lower().startswith(("text_encoders/", "clip/", "vae/", "loras/", "model_patches/", "controlnet/"))
        ]

    enc_all = [f for f in st_files if f.lower().startswith(("text_encoders/", "clip/"))]
    enc_primary = [
        f
        for f in enc_all
        if "_pe_" not in f.lower()
        and "prompt_enhancer" not in f.lower()
        and not ("qwen3.5_9b" in f.lower() and any("qwen3vl" in x.lower() or "minimax" in x.lower() for x in enc_all))
    ]
    enc_candidates = enc_primary or enc_all
    vae_candidates = [f for f in st_files if f.lower().startswith("vae/")]

    component_vram_budget = max(8.0, vram - 3.0)
    diff_file = _pick_comfy_component(
        diff_candidates,
        files,
        spec_name=spec_name,
        budget_gib=component_vram_budget,
        explicit_file=chosen_file if chosen_file in diff_candidates else "",
    )

    llm_repo, llm_rev, llm_file = "", "main", ""
    if llm_url:
        p_llm = parse_hf_url(llm_url)
        if p_llm and p_llm[2]:
            llm_repo, llm_rev, llm_file = p_llm[0], p_llm[1], p_llm[2]
    if not llm_file and enc_candidates:
        llm_repo, llm_rev = repo_info.repo, repo_info.rev
        llm_file = _pick_comfy_component(enc_candidates, files, spec_name=spec_name, budget_gib=component_vram_budget)

    vae_repo, vae_rev, vae_file = "", "main", ""
    if vae_url:
        p_vae = parse_hf_url(vae_url)
        if p_vae and p_vae[2]:
            vae_repo, vae_rev, vae_file = p_vae[0], p_vae[1], p_vae[2]
    if not vae_file and vae_candidates:
        vae_repo, vae_rev = repo_info.repo, repo_info.rev
        vae_file = _pick_comfy_component(vae_candidates, files, spec_name=spec_name, budget_gib=component_vram_budget)

    # If the combined weights + activation headroom exceed VRAM, try a tighter per-component budget
    # so smaller quants (e.g. int8_convrot instead of bf16) keep the whole pipeline comfortably in VRAM.
    if vram > 0 and not chosen_file and not llm_url:
        est_total = (files.get(diff_file, 0) + files.get(llm_file, 0) + files.get(vae_file, 0)) / GIB
        if est_total + 6.0 > vram:
            tight_budget = max(6.0, (vram - 6.0) * 0.48)
            d_tight = _pick_comfy_component(diff_candidates, files, spec_name=spec_name, budget_gib=tight_budget)
            e_tight = _pick_comfy_component(enc_candidates, files, spec_name=spec_name, budget_gib=tight_budget) if enc_candidates else ""
            tight_total = (files.get(d_tight, 0) + files.get(e_tight, 0) + files.get(vae_file, 0)) / GIB
            if tight_total < est_total and (tight_total + 6.0 <= vram or est_total + 3.0 > vram):
                diff_file = d_tight
                if enc_candidates:
                    llm_file = e_tight

    diff_gib = (files.get(diff_file, 0) / GIB) if diff_file else 0.0
    if llm_file:
        if (llm_repo, llm_rev) == (repo_info.repo, repo_info.rev):
            enc_gib = files.get(llm_file, 0) / GIB
        else:
            try:
                enc_gib = fetch_repo_info(llm_repo, llm_rev, token=token).files.get(llm_file, 0) / GIB
            except Exception:
                enc_gib = 8.0
    else:
        enc_gib = 0.0
    if vae_file:
        if (vae_repo, vae_rev) == (repo_info.repo, repo_info.rev):
            vae_gib = files.get(vae_file, 0) / GIB
        else:
            try:
                vae_gib = fetch_repo_info(vae_repo, vae_rev, token=token).files.get(vae_file, 0) / GIB
            except Exception:
                vae_gib = 1.0
    else:
        vae_gib = 0.0

    weights_gib = diff_gib + enc_gib + vae_gib
    peak_component_gib = max(diff_gib, enc_gib, vae_gib) + 3.0
    needed_vram = weights_gib + 3.0
    fits_vram = vram > 0 and needed_vram <= vram
    fits_with_offload = vram >= 10.0 and peak_component_gib <= vram + ram * 0.7 and weights_gib <= vram + ram * 0.85

    rlower = repo_info.repo.lower()
    if "minimax" in rlower and "h3" in rlower:
        comfy_arch = "minimax_h3"
    elif "qwen-image" in rlower or "qwen_image" in rlower:
        comfy_arch = "qwen_image"
    elif "flux" in rlower:
        comfy_arch = "flux"
    elif "sd3" in rlower:
        comfy_arch = "sd3"
    else:
        comfy_arch = "generic"

    infos: list[str] = [f"ComfyUI split-component repo detected ({comfy_arch}) — selecting best variant per role for {spec_name}:"]
    if diff_file:
        infos.append(f"  Diffusion: {diff_file} ({diff_gib:.1f} GiB)")
    if llm_file:
        infos.append(f"  Encoder:   {llm_file} ({enc_gib:.1f} GiB)")
    if vae_file:
        infos.append(f"  VAE:       {vae_file} ({vae_gib:.1f} GiB)")

    warnings: list[str] = []
    errors: list[str] = []
    rec_gpu, rec_hm, rec_label = "", False, ""
    if not diff_file:
        errors.append(f"No diffusion/checkpoint .safetensors file found in ComfyUI repo {repo_info.repo}.")
    elif not fits_with_offload:
        rec_gpu, rec_hm, rec_label = recommend_gpu(peak_component_gib + 2.0, spec_name, high_mem)
        errors.append(
            f"ComfyUI {category} model (peak component ~{peak_component_gib:.1f} GiB, selected total {weights_gib:.1f} GiB) "
            f"is too large for {spec_name} (VRAM {vram:.1f} GiB + RAM {ram:.0f} GiB)."
        )
    elif not fits_vram:
        rec_gpu, rec_hm, rec_label = recommend_gpu(needed_vram, spec_name, high_mem)
        if not rec_gpu:
            rec_gpu, rec_hm, rec_label = recommend_gpu(peak_component_gib + 2.0, spec_name, high_mem)
        warnings.append(
            f"Selected ComfyUI weights ({weights_gib:.1f} GiB total, peak ~{peak_component_gib:.1f} GiB) exceed "
            f"{spec_name} VRAM ({vram:.1f} GiB). ComfyUI --lowvram sequential offload will be enabled."
        )

    selected_files = [f for f in (diff_file, llm_file if llm_repo == repo_info.repo else "", vae_file if vae_repo == repo_info.repo else "") if f]
    return ModelPlan(
        category=category,
        engine="comfyui",
        repo=repo_info.repo,
        rev=repo_info.rev,
        name=repo_info.repo.split("/")[-1],
        slug=slug,
        model_type=f"{category}-comfyui",
        arch=comfy_arch,
        files=selected_files,
        first_file=diff_file,
        weights_gib=weights_gib,
        llm_repo=llm_repo,
        llm_rev=llm_rev,
        llm_file=llm_file,
        vae_repo=vae_repo,
        vae_rev=vae_rev,
        vae_file=vae_file,
        gpu=spec_name,
        high_mem=high_mem,
        vram_gib=vram,
        ram_gib=ram,
        needed_vram_gib=needed_vram,
        fits_vram=fits_vram,
        fits_with_offload=fits_with_offload,
        recommended_gpu=rec_gpu,
        recommended_high_mem=rec_hm,
        recommended_gpu_label=rec_label,
        use_cpu_offload=not fits_vram,
        infos=infos,
        warnings=warnings,
        errors=errors,
        meta={"comfy_arch": comfy_arch},
    )


def _analyze_media_diffusers(
    repo_info: RepoInfo,
    *,
    category: str,
    engine: str,
    slug: str,
    spec_name: str,
    high_mem: bool,
    vram: float,
    ram: float,
) -> ModelPlan:
    # Estimate fp16/bf16 weights from safetensors/bin files (avoid counting duplicate formats)
    safetensors_bytes = sum(s for f, s in repo_info.files.items() if f.lower().endswith(".safetensors"))
    if safetensors_bytes > 0:
        weights_gib = safetensors_bytes / GIB
    else:
        bin_bytes = sum(s for f, s in repo_info.files.items() if f.lower().endswith((".bin", ".pt", ".pth")))
        weights_gib = bin_bytes / GIB if bin_bytes else 6.0

    activation_gib = {"image": 2.5, "music": 2.5, "video": 5.0}[category]
    needed_vram = weights_gib + activation_gib
    fits_vram = vram > 0 and needed_vram <= vram
    fits_with_offload = vram >= 10.0 and weights_gib <= vram + ram * 0.75
    warnings: list[str] = []
    errors: list[str] = []
    rec_gpu, rec_hm, rec_label = "", False, ""

    if not fits_with_offload:
        errors.append(
            f"{category.capitalize()} model (~{weights_gib:.1f} GiB weights) is too large for {spec_name} "
            f"(VRAM {vram:.1f} GiB + RAM {ram:.0f} GiB)."
        )
    elif not fits_vram:
        rec_gpu, rec_hm, rec_label = recommend_gpu(needed_vram, spec_name, high_mem)
        warnings.append(
            f"This {category} model (~{needed_vram:.1f} GiB needed) exceeds {spec_name} VRAM ({vram:.1f} GiB). "
            "CPU offload" + (" + VAE tiling" if category == "video" else "") + " will be enabled (slower generation)."
        )

    return ModelPlan(
        category=category,
        engine=engine,
        repo=repo_info.repo,
        rev=repo_info.rev,
        name=repo_info.repo.split("/")[-1],
        slug=slug,
        model_type=f"{category}-diffusers" if category == "image" else category,
        arch=category,
        weights_gib=weights_gib,
        gpu=spec_name,
        high_mem=high_mem,
        vram_gib=vram,
        ram_gib=ram,
        needed_vram_gib=needed_vram,
        fits_vram=fits_vram,
        fits_with_offload=fits_with_offload,
        recommended_gpu=rec_gpu,
        recommended_high_mem=rec_hm,
        recommended_gpu_label=rec_label,
        use_cpu_offload=not fits_vram,
        use_vae_tiling=(category == "video"),
        warnings=warnings,
        errors=errors,
    )
