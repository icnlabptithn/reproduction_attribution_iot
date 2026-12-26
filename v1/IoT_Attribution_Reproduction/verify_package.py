"""Check distributed files without installing scientific dependencies."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    expected, relative = line.split("  ", 1)
    path = root / relative
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"PACKAGE FAIL: {relative}")
print("PACKAGE PASS")
