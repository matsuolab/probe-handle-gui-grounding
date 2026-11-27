"""Extract the sampled screenshots from the AgentNet Ubuntu split-zip archive.

Prerequisite:
    ubuntu_images/images.z01..z13 and images.zip have been downloaded under
    <DATA_DIR>/ubuntu_images/.

Steps:
    1. Use ``zip -s 0 images.zip --out merged.zip`` to recombine the spanned
       archive into a single zip readable by zipfile.
    2. Read the desired image filenames from samples_agentnet.jsonl. With
       ``--lora-train`` also take, for every trajectory of the trajectory file,
       the screenshot of its first step with a parseable click (the screenshots
       scripts/heads/build_lora_sft_data.py looks up).
    3. Open merged.zip and extract just those filenames to
       <DATA_DIR>/agentnet_imgs/.

The merged zip is large (~80 GB) and is removed after extraction.

Usage:
    uv run python scripts/data/extract_agentnet_images.py [--lora-train]
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from probe_handle.paths import DATA_DIR

ZIP_DIR = DATA_DIR / "ubuntu_images"
SPLIT_ZIP = ZIP_DIR / "images.zip"
MERGED_ZIP = ZIP_DIR / "merged.zip"
SAMPLES_FILE = DATA_DIR / "samples_agentnet.jsonl"
IMG_OUT_DIR = DATA_DIR / "agentnet_imgs"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
# first-click rule of scripts/heads/build_lora_sft_data.py
CLICK_RE = re.compile(r"click\([^)]*x\s*=\s*([\d.]+)\s*,\s*y\s*=\s*([\d.]+)")


def merge_split_zip() -> None:
    """Combine ``images.z01..images.zip`` into ``merged.zip``."""
    if MERGED_ZIP.exists():
        print(f"merged zip already exists at {MERGED_ZIP}")
        return
    print(f"Merging split zip into {MERGED_ZIP} ...")
    subprocess.run(
        ["zip", "-s", "0", str(SPLIT_ZIP), "--out", str(MERGED_ZIP)],
        check=True,
    )
    print(f"Merged size: {MERGED_ZIP.stat().st_size / 1e9:.1f} GB")


def load_needed_images() -> list[str]:
    """Return the list of image filenames in samples_agentnet.jsonl."""
    names: list[str] = []
    with SAMPLES_FILE.open() as fh:
        for line in fh:
            row = json.loads(line)
            names.append(row["image"])
    return names


def load_training_images() -> list[str]:
    """Screenshot of the first step with a parseable click, for every trajectory."""
    names: list[str] = []
    with TRAJ_FILE.open() as fh:
        for line in fh:
            traj = json.loads(line)
            for step in traj.get("traj", []):
                code = step.get("value", {}).get("code", "") or ""
                if CLICK_RE.search(code):
                    if step.get("image"):
                        names.append(step["image"])
                    break
    return names


def find_in_zip(zf: zipfile.ZipFile, target_name: str) -> str | None:
    """Return the full archive path for ``target_name`` (basename match)."""
    # Build basename → full path map once on first call (cached on attribute).
    cache: dict[str, str] | None = getattr(zf, "_basename_cache", None)
    if cache is None:
        cache = {}
        for info in zf.infolist():
            base = Path(info.filename).name
            cache.setdefault(base, info.filename)
        zf._basename_cache = cache  # type: ignore[attr-defined]
    return cache.get(target_name)


def main() -> None:
    """Run extraction."""
    merge_split_zip()
    needed = load_needed_images()
    if "--lora-train" in sys.argv[1:]:
        needed = list(dict.fromkeys([*needed, *load_training_images()]))
    print(f"Need {len(needed)} images")
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)

    extracted = 0
    missing: list[str] = []
    with zipfile.ZipFile(MERGED_ZIP) as zf:
        for name in needed:
            target_path = IMG_OUT_DIR / name
            if target_path.exists():
                extracted += 1
                continue
            arc_path = find_in_zip(zf, name)
            if arc_path is None:
                missing.append(name)
                continue
            with zf.open(arc_path) as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    print(f"Extracted {extracted}/{len(needed)} images")
    if missing:
        print(f"Missing: {len(missing)} (first 5: {missing[:5]})")

    # Clean up merged zip to free disk.
    if MERGED_ZIP.exists():
        size_gb = MERGED_ZIP.stat().st_size / 1e9
        MERGED_ZIP.unlink()
        print(f"Removed merged zip ({size_gb:.1f} GB)")


if __name__ == "__main__":
    main()
