# SPDX-License-Identifier: MIT
"""SuperMimic adapted for Unitree Go2-W (four-wheeled-legged quadruped) on Isaac Lab 2.3."""

from __future__ import annotations

import os
import sys


def exit_fast(code: int = 0) -> None:
    """Flush stdio and exit without hanging on Omniverse Kit shutdown."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(int(code))


__all__ = ["exit_fast"]
