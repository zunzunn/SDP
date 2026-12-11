"""Model file integrity check using SHA-256.

Save the hash of a trusted model file once, then check it before loading the
model. If anyone changes even one byte of the file, the check fails.

    python -m security.integrity write artifacts/food_model.pt
    python -m security.integrity verify artifacts/food_model.pt
"""

import hashlib
import sys
from pathlib import Path


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_file_for(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".sha256")


def write_hash(path: str | Path) -> str:
    value = sha256_of(path)
    hash_file_for(path).write_text(value + "\n")
    return value


def verify(path: str | Path) -> bool:
    expected = hash_file_for(path).read_text().strip()
    return sha256_of(path) == expected


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in {"write", "verify"}:
        print(__doc__)
        return 2
    command, path = sys.argv[1], sys.argv[2]
    if command == "write":
        print(f"Saved SHA-256 {write_hash(path)}")
        return 0
    ok = verify(path)
    print("OK: model file matches the trusted hash" if ok else "FAILED: model file was changed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
