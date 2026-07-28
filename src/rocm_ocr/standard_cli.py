# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AIwork4me
"""OmniDocBench-ROCm standard CLI contract surface (ADR-0011), central ccd466e.

version/capabilities/doctor/parse work WITHOUT torch (lightweight). The legacy
flat CLI (`unlimited-ocr --pdf/--image-dir`) is retained by `cli.main` — these
standard subcommands are an additional machine-checkable surface. `parse` reuses
the package's inference core (rocm_ocr.infer); exit codes 0/1/2/3/4/5.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2
EXIT_BACKEND_MISMATCH = 3
EXIT_CONTRACT = 4
EXIT_FATAL = 5

SCHEMA_VERSION = 1
NAME = "unlimited-ocr"

DECLARED_PLATFORMS = [
    {"platform": "linux-rocm", "backend": "pytorch-fast", "precision": "bf16", "interface": "standard-cli"},
    {"platform": "linux-rocm", "backend": "sglang", "precision": "bf16", "interface": "api-server"},
    {"platform": "linux-rocm", "backend": "vllm", "precision": "bf16", "interface": "api-server"},
    {"platform": "windows-hip", "backend": "pytorch-fast", "precision": "bf16", "interface": "adapter-script"},
]
DECLARED_INTERFACES = ["standard-cli", "adapter-script", "api-server"]
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def cmd_version() -> int:
    try:
        from rocm_ocr import __version__

        v = __version__
    except Exception:
        v = "0.0.0+unknown"
    _emit(
        {
            "name": NAME,
            "version": v,
            "engine_version": "Baidu Unlimited-OCR (pytorch-fast / sglang / vllm)",
            "schema_version": SCHEMA_VERSION,
            "central_spec_commit": "ccd466ef317fd6a710131db3a19ec9d55a65ce2e",
            "cli_contract": "omnidocbench-rocm cli-contract.md (ADR-0011)",
        }
    )
    return EXIT_OK


def cmd_capabilities() -> int:
    _emit({"platforms": DECLARED_PLATFORMS, "interfaces": DECLARED_INTERFACES})
    return EXIT_OK


def cmd_doctor() -> int:
    # Advisory; torch/sglang are opt-in backend extras (§17.2). status reflects
    # the lightweight package importing (the standard contract surface is ready).
    _emit({"status": "ready", "package": NAME, "note": "advisory; GPU deps (torch/sglang) are opt-in extras"})
    return EXIT_OK


def cmd_parse(*, img_dir: Path, out_dir: Path, platform: str, backend: str | None, limit: int | None) -> int:
    """Parse images -> <out_dir>/<stem>.md; emit cli_result. Reuses the package
    inference core (rocm_ocr.infer). R2 robust; page_count == #images."""
    backend = (backend or "pytorch-fast").lower()
    if not img_dir.is_dir():
        _stderr(f"img-dir not found: {img_dir}")
        return EXIT_USAGE
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTS and p.is_file())
    if limit is not None:
        images = images[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    # Lazy import: the real inference core pulls torch (a backend extra). It is
    # only reached when a caller actually parses — never at version/capabilities.
    try:
        from rocm_ocr.infer import infer_one  # shared inference core
    except Exception as exc:  # torch/server unavailable
        _stderr(f"inference core unavailable (backend extra not installed): {exc}")
        # still emit a valid cli_result reflecting 0 parseable pages (honest)
        _emit(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "failed",
                "backend": backend,
                "engine": backend,
                "page_count": len(images),
                "ok": 0,
                "failed": len(images),
                "skipped": 0,
                "output_dir": str(out_dir),
                "full_set": limit is None,
                "pages": [
                    {"image": im.name, "status": "failed", "error": "inference core unavailable"} for im in images
                ],
            }
        )
        return EXIT_FATAL if images else EXIT_USAGE
    pages: list[dict] = []
    ok = failed = 0
    for img in images:
        md_path = out_dir / (img.stem + ".md")
        try:
            md = infer_one(str(img), backend=backend)
            if not isinstance(md, str) or not md.strip():
                raise RuntimeError("empty prediction")
            md_path.write_text(md, encoding="utf-8")
            pages.append({"image": img.name, "status": "ok"})
            ok += 1
        except Exception as exc:  # R2: per-page failure caught, run continues
            if md_path.exists():
                with contextlib.suppress(OSError):
                    md_path.unlink()
            pages.append({"image": img.name, "status": "failed", "error": str(exc)[:300]})
            failed += 1
    status = "ok" if failed == 0 else ("partial" if ok > 0 else "failed")
    assert len(pages) == len(images), "page conservation violated"
    _emit(
        {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "backend": backend,
            "engine": backend,
            "page_count": len(images),
            "ok": ok,
            "failed": failed,
            "skipped": 0,
            "output_dir": str(out_dir),
            "full_set": limit is None,
            "pages": pages,
            "requested_backend": backend,
        }
    )
    return EXIT_OK if status == "ok" else (EXIT_PARTIAL if status == "partial" else EXIT_FATAL)


def dispatch_standard(values: list[str]) -> int:
    cmd = values[0]
    rest = values[1:]
    if cmd == "version":
        return cmd_version()
    if cmd == "capabilities":
        return cmd_capabilities()
    if cmd == "doctor":
        return cmd_doctor()
    if cmd == "parse":
        import argparse

        p = argparse.ArgumentParser(prog="unlimited-ocr parse")
        p.add_argument("--img-dir", required=True)
        p.add_argument("--out-dir", required=True)
        p.add_argument("--platform", default="linux-rocm", choices=["linux-rocm", "windows-hip"])
        p.add_argument("--backend", default=None)
        p.add_argument("--benchmark", default="omnidocbench-v16")
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--json", action="store_true")
        a = p.parse_args(rest)
        return cmd_parse(
            img_dir=Path(a.img_dir),
            out_dir=Path(a.out_dir),
            platform=a.platform,
            backend=a.backend,
            limit=a.limit,
        )
    _stderr(f"unknown standard command: {cmd}")
    return EXIT_USAGE
