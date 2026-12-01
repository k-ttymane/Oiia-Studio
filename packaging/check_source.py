"""Compile application and build sources with the actual build interpreter, without writing pyc files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    count = 0
    for folder in ("oiia", "packaging", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            compile(path.read_bytes(), str(path), "exec")
            count += 1
    print(f"Source syntax OK: {count} Python files (Python {sys.version.split()[0]}).", flush=True)

if __name__ == "__main__":
    main()
