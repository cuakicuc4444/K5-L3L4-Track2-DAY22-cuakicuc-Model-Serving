"""KV cache arithmetic from a Hugging Face config.json, and the KV line llama-server prints.

Standard attention (Qwen3, Llama, Gemma without sliding windows) keeps, for every token of context,
one K vector and one V vector per KV head in every layer:

    bytes/token = 2 (K and V) x layers x kv_heads x head_dim x bytes per element

Hybrid models (Qwen3.5/Qwen4 Gated DeltaNet, Kimi Linear) and MLA models (DeepSeek) break this formula:
part of their memory is a fixed state per request, not per token. `kv_bytes_per_token` refuses them
instead of returning a wrong number.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# bytes per element for the cache types llama.cpp accepts in -ctk / -ctv
CACHE_TYPE_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,  # 32 int8 + one fp16 scale per block of 32
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}


def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # multimodal / nested configs keep the language model under text_config
    return cfg.get("text_config", cfg)


def attention_shape(cfg: dict) -> dict:
    """layers, kv_heads and head_dim, with the same fallbacks transformers uses."""
    if "kv_lora_rank" in cfg:
        raise ValueError("MLA model (kv_lora_rank in config): KV is a compressed latent, not 2 x kv_heads x head_dim")
    if cfg.get("layer_types") and any(t != "full_attention" for t in cfg["layer_types"]):
        raise ValueError("hybrid model (layer_types is not all full_attention): count only the attention layers and add the fixed state")
    if cfg.get("sliding_window") and cfg.get("use_sliding_window"):
        raise ValueError("sliding-window attention: KV stops growing at the window size")
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads") or heads
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    return {"layers": layers, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim}


def kv_bytes_per_token(cfg: dict, cache_type: str = "f16") -> float:
    s = attention_shape(cfg)
    cache_type = cache_type.lower()
    if cache_type not in CACHE_TYPE_BYTES:
        supported = ", ".join(sorted(CACHE_TYPE_BYTES))
        raise ValueError(f"unknown KV cache type {cache_type!r}; supported types: {supported}")
    return 2 * s["layers"] * s["kv_heads"] * s["head_dim"] * CACHE_TYPE_BYTES[cache_type]


def kv_mib(cfg: dict, n_ctx: int, cache_type: str = "f16") -> float:
    """KV buffer for n_ctx cells, in MiB (what llama-server prints)."""
    return kv_bytes_per_token(cfg, cache_type) * n_ctx / 2**20


# In llama.cpp b12977 these lines only appear with -v (verbose). Seen on Apple M4, Qwen3-0.6B, -c 4096:
#   llama_kv_cache:       MTL0 KV buffer size =     0.00 MiB        <- dry "fit" pass
#   llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
_SIZE_LINE = re.compile(
    r"size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(\d+)\s*cells,\s*(\d+)\s*layers.*?K \((\w+)\):\s*([\d.]+)\s*MiB,\s*V \((\w+)\):\s*([\d.]+)\s*MiB"
)
_BUFFER_LINE = re.compile(r"(\w+)\s+KV buffer size\s*=\s*([\d.]+)\s*MiB")


def parse_server_log(text: str) -> dict:
    """Pull the KV numbers out of a llama-server / llama-cli log. Returns {} when nothing matches."""
    out: dict = {}
    size_matches = list(_SIZE_LINE.finditer(text))
    real_sizes = [m for m in size_matches if float(m.group(1)) > 0]
    m = real_sizes[-1] if real_sizes else None
    if m:
        out.update(
            total_mib=float(m.group(1)), cells=int(m.group(2)), layers=int(m.group(3)),
            k_type=m.group(4), k_mib=float(m.group(5)), v_type=m.group(6), v_mib=float(m.group(7)),
        )
    # llama.cpp first does a dry "fit" pass that prints 0.00 MiB, then the real allocation: keep the last line per device
    buffers = {}
    for b in _BUFFER_LINE.finditer(text):
        buffers[b.group(1)] = float(b.group(2))
    if buffers:
        out["buffers_mib"] = buffers
        # Prefer the authoritative llama_kv_cache "size =" line when it exists.
        # It already contains the allocation total and can differ from summing device buffers.
        out.setdefault("total_mib", sum(v for v in buffers.values() if v > 0))
    n_ctx = re.findall(r"n_ctx\s*=\s*(\d+)", text)
    if n_ctx:
        out["n_ctx"] = int(n_ctx[-1])
    return out
