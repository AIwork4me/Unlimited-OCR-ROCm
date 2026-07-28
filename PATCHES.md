# PATCHES — Vendored vLLM Files (§17.6)

`patches/vllm/` carries files extracted from the vLLM main branch because the
ROCm `rocm721` nightly wheel (v0.20.2) predates the Unlimited-OCR model
registration (which requires vLLM 0.25.0+). Per the official vLLM recipe
(https://recipes.vllm.ai/baidu/Unlimited-OCR), vLLM has native support for
`baidu/Unlimited-OCR`; only these wrapper files are missing in the ROCm nightly.

## Provenance + hashes (sha256[:16], computed against the committed files)

| file | size | sha256[:16] | source | purpose |
|---|---|---|---|---|
| `patches/vllm/unlimited_ocr.py` | 10224 B | `003474a5c441d2fc` | vLLM main (v0.25.0+) | `UnlimitedOCRForCausalLM` model class (thin wrapper around `DeepseekOCRForCausalLM`) |
| `patches/vllm/configs/unlimited_ocr.py` | 1452 B | `4aae6ffdd795e296` | vLLM main (v0.25.0+) | model config registration |
| `patches/vllm/processors/unlimited_ocr.py` | 1711 B | `497c4e826e74ab59` | vLLM main (v0.25.0+) | `NGramPerReqLogitsProcessor` (n-gram anti-repetition) |
| `patches/vllm/README.md` | 1551 B | `91e5861cb66e3a7a` | this repo | patch provenance doc |

- **upstream repo:** https://github.com/vllm-project/vllm
- **upstream commit:** NOT pinned to an exact SHA in `patches/vllm/README.md` — the
  files are described as "extracted from the vLLM main branch (v0.25.0+)". **Action
  item:** pin the exact upstream commit per file and record it here (a CI check
  should assert each file is byte-identical to its pinned upstream source).
- **byte-identical:** intended to be verbatim copies of upstream (no local edits).
  Any future local edit MUST be recorded here with a diff + reason.
- **ROCm issue:** the ROCm `rocm721` nightly channel lags vLLM main; the base
  `deepseek_ocr.py` support IS present in v0.20.2, only these wrappers are missing.
- **upstream issue/PR:** none referenced in `patches/vllm/README.md`.
- **applicable version:** vLLM ROCm `rocm721` nightly v0.20.2 (the serving path is
  experimental and currently FAILING — see model_card_v2.json vllm result).
- **removal condition:** delete this directory once the ROCm `rocm721` wheel
  reaches v0.25.0+ (native Unlimited-OCR support), and remove the `sglang`/`vllm`
  vendoring from the install path.

## CI check (recommended)
Assert each `patches/vllm/*.py` sha256 matches the value above (or a pinned
upstream-commit sha) so silent drift is caught. The hashes above are the
authoritative committed-artifact digests.
