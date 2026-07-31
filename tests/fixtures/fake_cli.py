#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiwork4me
"""FAKE standard-CLI fixture for benchmark-omnidocbench-v16 conformance (contract
machinery, no GPU) — as the central repo does in its own CI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _e(o):
    sys.stdout.write(json.dumps(o, indent=2) + "\n")


def main(a):
    c = a[0] if a else ""
    if c == "version":
        _e({"name": "unlimited-ocr-fake", "version": "0.0.0-fixture", "schema_version": 1})
        return 0
    if c == "capabilities":
        _e({"platforms": [{"platform": "linux-rocm", "backend": "pytorch-fast"}], "interfaces": ["standard-cli"]})
        return 0
    if c == "doctor":
        _e({"status": "ready"})
        return 0
    if c == "parse":
        ig = od = be = ""
        i = 1
        while i < len(a):
            x = a[i]
            if x == "--img-dir":
                ig = a[i + 1]
                i += 2
            elif x == "--out-dir":
                od = a[i + 1]
                i += 2
            elif x == "--backend":
                be = a[i + 1]
                i += 2
            elif x in ("--platform", "--benchmark"):
                i += 2
            elif x == "--json":
                i += 1
            else:
                i += 1
        imgs = sorted(p for p in Path(ig).iterdir() if p.suffix.lower() in _EXT) if ig else []
        Path(od).mkdir(parents=True, exist_ok=True)
        pages = []
        for im in imgs:
            (Path(od) / (im.stem + ".md")).write_text("# fake\n", encoding="utf-8")
            pages.append({"image": im.name, "status": "ok", "seconds": 0.001})
        ac = be or "pytorch-fast"
        _e(
            {
                "schema_version": 1,
                "status": "ok",
                "backend": ac,
                "engine": ac,
                "page_count": len(imgs),
                "ok": len(imgs),
                "failed": 0,
                "skipped": 0,
                "output_dir": od,
                "full_set": True,
                "pages": pages,
            }
        )
        return 0
    print(f"fake_cli: unknown {c!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
