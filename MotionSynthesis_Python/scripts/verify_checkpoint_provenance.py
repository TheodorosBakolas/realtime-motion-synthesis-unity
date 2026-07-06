"""Verify the deployed lstm_attn_pca checkpoints match their recorded hashes.

Reads lstm_attn_pca_model/checkpoints/SHA256SUMS and checks each listed .pth file.
Exit code 0 if everything matches, 1 otherwise.

    python scripts/verify_checkpoint_provenance.py
"""
import hashlib
import sys
from pathlib import Path

CHECKPOINTS_DIR = Path(__file__).resolve().parent.parent / "lstm_attn_pca_model" / "checkpoints"
MANIFEST = CHECKPOINTS_DIR / "SHA256SUMS"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not MANIFEST.exists():
        print(f"ERROR: manifest not found: {MANIFEST}")
        return 1

    ok = True
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        # each manifest line must be "<sha256><space><name>" (coreutils
        # sha256sum format), so a '*' binary-mode marker would have to be stripped
        # first, otherwise the name would not match a real checkpoint path.
        expected, name = line.split(maxsplit=1)
        path = CHECKPOINTS_DIR / name
        if not path.exists():
            print(f"MISSING  {name}")
            ok = False
            continue
        actual = sha256(path)
        if actual == expected.lower():
            print(f"OK       {name}")
        else:
            print(f"MISMATCH {name}\n           expected {expected}\n           actual   {actual}")
            ok = False

    print("\nAll checkpoints verified." if ok else "\nVerification FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
