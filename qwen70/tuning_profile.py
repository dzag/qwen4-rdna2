"""Put Strata's calibrated Qwen4 40x256 expert profile (STRP v1) at a path, safely.

Why: on HIP, `ensure_gguf_profile` writes the *uniform* profile for a GGUF install and never
upgrades it (only CUDA migrates to terminal/data/qwen4_strp_ranks.bin). The engine pre-fills
the VRAM expert cache in profile order, so a uniform profile starts the cache cold.

Safety: uses the installed control package's own validator and atomic writer. It writes only
when the target is missing or byte-identical to the stock uniform profile. A learned, custom
or already-calibrated file is never touched. No GPU, no network.

Run with the Strata control Python, for example:
  C=~/.local/share/strata/components/control/0.1.96
  PYTHONPATH=$C $C/python/bin/python3 tuning_profile.py /path/to/expert-profile.bin [--dry-run]
"""
import hashlib
import sys
from pathlib import Path

from strata_control import qwen4_family as q


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--dry-run"]
    dry = len(args) != len(argv)
    if len(args) != 1:
        print(__doc__)
        return 2
    dst = Path(args[0]).expanduser()
    cal = q.load_calibrated_profile(40, 256)  # checks STRP magic, version 1, 40x256, length
    if cal is None:
        print(f"error: bundled calibrated profile missing or invalid: {q.CALIBRATED_PROFILE_FILE}")
        return 1
    sha = lambda b: hashlib.sha256(b).hexdigest()[:12]  # noqa: E731
    if dst.exists():
        cur = dst.read_bytes()
        if cur == cal:
            print(f"ok: {dst} is already the calibrated profile ({sha(cal)})")
            return 0
        if not q.is_uniform_profile_file(dst, n_layer=40, n_expert=256):
            print(f"keep: {dst} is a custom or learned profile ({sha(cur)}); not changed")
            return 3
    if dry:
        print(f"would write calibrated profile ({sha(cal)}) to {dst}")
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    q._atomic_write_bytes(dst, cal)
    print(f"wrote calibrated profile ({sha(cal)}) to {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
