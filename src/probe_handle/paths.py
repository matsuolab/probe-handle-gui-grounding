"""Filesystem roots and checkpoint resolution shared by every script.

Roots, in resolution order:
  1. an explicit environment variable (VLM_GS_DATA / VLM_GS_RESULTS / VLM_GS_ADAPTERS),
  2. <root>/<name>, where <root> is VLM_GS_ROOT if set and the current working
     directory otherwise (run the scripts from the repository root).

    DATA_DIR      datasets and derived sample files        (default ./data)
    RESULTS_DIR   everything the scripts write             (default ./results)
    ADAPTERS_DIR  LoRA adapters written by the LoRA script (default ./adapters)

Checkpoints are loaded by Hugging Face repository id; the Hugging Face cache
location follows the usual HF_HOME / HF_HUB_CACHE variables. `model_snapshot()`
returns the local directory of a pinned snapshot for the scripts that read
weight files directly.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("VLM_GS_ROOT") or Path.cwd())
DATA_DIR = Path(os.environ.get("VLM_GS_DATA") or PROJECT_ROOT / "data")
RESULTS_DIR = Path(os.environ.get("VLM_GS_RESULTS") or PROJECT_ROOT / "results")
ADAPTERS_DIR = Path(os.environ.get("VLM_GS_ADAPTERS") or PROJECT_ROOT / "adapters")


def model_snapshot(repo_id: str, revision: str | None = None) -> str:
    """Local directory of an HF model snapshot, downloading on first use.

    Resolves via the HF cache (no-op when already cached). `revision` pins the
    exact commit of the checkpoint repository.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, revision=revision)
