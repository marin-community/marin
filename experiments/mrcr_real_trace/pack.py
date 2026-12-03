"""Assemble the trace packet (code + pinned pool) and its SHA256SUMS; print the content digest."""
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ("worker.py", "job.py", "relay.py", "transport.py")


def pack(pool_dir, dest):
    pool_dir, dest = Path(pool_dir), Path(dest)
    dest.mkdir(parents=True)
    (dest / "pool").mkdir()
    for name in CODE:
        shutil.copy2(HERE / name, dest / name)
    for path in sorted(pool_dir.glob("*.jsonl.gz")) + [pool_dir / "manifest.json"]:
        shutil.copy2(path, dest / "pool" / path.name)
    lines = []
    for path in sorted(p for p in dest.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(dest).as_posix()}")
    manifest = ("\n".join(lines) + "\n").encode()
    (dest / "SHA256SUMS").write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest()


if __name__ == "__main__":
    print(pack(sys.argv[1], sys.argv[2]))
