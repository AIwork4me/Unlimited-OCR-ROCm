# Migration Record — Unlimited-OCR-ROCm → ROCmDoc Model Repository Standard v1

Decision log, not a benchmark report. No unrun GPU test is claimed.

## Central lock
- central: AIwork4me/OmniDocBench-ROCm `ccd466ef317fd6a710131db3a19ec9d55a65ce2e` (`.rocmdoc/spec-lock.json`)
- migrated 2026-07-27; mode `all-safe`. baseline `a008f73ea8b7783aa4e4243d477bb19daaae391b` (branch `feat/p1-platform-contract`; 4 user-modified `scripts/*.sh` left untouched).

## Structural fixes
`NOTICE` + `REPRO.yaml` were missing — created (ADR-0006/ADR-0003). v1
`model_card.json` retained (overall=null is schema-valid).

## Standard CLI + legacy compat (§17.3)
Added `version`/`capabilities`/`doctor`/`parse` subcommands (`src/rocm_ocr/standard_cli.py`),
dispatched first in `cli.main` (now returns an int exit code). The legacy flat CLI
(`unlimited-ocr --pdf/--image-dir`) is UNCHANGED and still works; legacy
`unlimited-ocr --version` is retained alongside the new `version --json`.

## Torch dependency split (§17.2)
Moved `torch`/`torchvision`/`torchaudio`/`transformers` from core `dependencies`
to a new `[backend]` extra. `import rocm_ocr` + `version`/`capabilities`/`doctor`
now run WITHOUT torch. Doctor must check `torch.version.hip` (a CPU/CUDA wheel
fails) — install from a verified ROCm wheel source.

## v2 results + the null-overall explanation (§17.5)
The v1 `model_card.json` carried `overall=null` because the platform-standard
score/publish was never executed. The README advertises **92.451 (PyTorch fast
path)** — recorded as a `submitted` result_record (documented; NO committed
platform metric_result/provenance artifact in `results/`):
- `…__pytorch-fast__…` 92.451 (PRIMARY, submitted). 4-GPU run — NOT single-GPU.
  Supersedes the prior baseline 91.97 (torch 2.5.1; same combination, older
  measurement — documented, NOT a separate result_id).
- `…__vllm__…` 22.3 (submitted, FAILING — first-token EOS on ~10% pages; forward-
  pass numerics, not R-SWA/config). 150-page sample, not full set.
- Baidu paper 93.92 (arxiv, NOT on the OmniDocBench leaderboard, not reproduced) →
  `docs/benchmark-context.md`, external only.

## Unverifiable claims (§17.5.6/7)
"16 GB VRAM", "zero accuracy loss", "production/stable", "1.88× lossless" are
README claims that need trackable artifact evidence; not promoted to assurance.
All Unlimited results capped at `submitted`. `reproducible-score` profile
**FAILs** (no created_at_utc/git_commit/artifact hashes) — honest, not faked.

## License (§18)
Repo code MIT; weights (Baidu Unlimited-OCR) = `unknown` (not verified; never
assumed open-source-ai). See `NOTICE` + `rocmdoc.yaml`.

## vLLM patch governance (§17.6)
`patches/vllm/` vendored files (model/config/processor wrappers missing in the
ROCm rocm721 nightly v0.20.2) recorded in `PATCHES.md` with sha256 + source +
removal condition. The serving path is experimental/FAILING.

## Conformance (central `ccd466e`)
| profile | result | against |
|---|---|---|
| structural | CONFORMANT | repo (NOTICE+REPRO added) |
| base | PASS | real `unlimited-ocr` CLI |
| runtime-core | PASS | real CLI |
| benchmark-omnidocbench-v16 | PASS | fake-CLI fixture |
| reproducible-score | **FAIL** | no platform evidence (created_at_utc/git_commit/hashes absent) — honest |

## Rollback
Additive: `rocmdoc.yaml`, `model_card_v2.json`, `.rocmdoc/spec-lock.json`, `NOTICE`,
`REPRO.yaml`, `PATCHES.md`, `docs/migrations/`, `docs/benchmark-context.md`,
`src/rocm_ocr/standard_cli.py`, `tests/fixtures/`, `scripts/generate_results_block.py`.
Edits: `pyproject.toml` (torch→[backend]), `src/rocm_ocr/cli.py` (standard dispatch +
`import sys` + `main` returns int), README generated block. User's 4 modified
`scripts/*.sh` untouched.
