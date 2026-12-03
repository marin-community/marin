"""Drop pool rows (every bucket) that the MRCR decontamination guard vetoes (local, CPU, parallel)."""
import gzip, json, sys
from multiprocessing import Pool
from pathlib import Path

BASE = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pilot-100-453456e333d0d21e")
_guard = None


def init():
    global _guard
    sys.path.insert(0, str(BASE))
    from decontam import Guard
    _guard = Guard(BASE / "b2/index")


def clean(line):
    row = json.loads(line)
    try:
        _guard.check([m["content"] for m in row["messages"]])
        return line, True
    except ValueError:
        return line, False


def main(src, dst, procs=10):
    src, dst = Path(src), Path(dst)
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["decontam_screen"] = {}
    with Pool(procs, initializer=init) as pool:
        for path in sorted(src.glob("*.jsonl.gz")):
            lines = list(gzip.open(path, "rt"))
            kept = 0
            with gzip.open(dst / path.name, "wt") as out:
                for line, ok in pool.imap(clean, lines, chunksize=50):
                    if ok:
                        out.write(line)
                        kept += 1
            manifest["decontam_screen"][path.name] = dict(read=len(lines), kept=kept, vetoed=len(lines) - kept)
            print(json.dumps({path.name: manifest["decontam_screen"][path.name]}), flush=True)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
