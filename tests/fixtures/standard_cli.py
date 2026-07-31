#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiwork4me
"""Entry shim so the central conformance runner invokes the REAL unlimited-ocr
standard CLI. Adds NO behavior. PYTHONPATH=src (or wheel)."""

import sys

from rocm_ocr.cli import main

if __name__ == "__main__":
    sys.exit(main())
