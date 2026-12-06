"""Upload the verified #763 caches and the arm catalog to a fresh cw-rno2a prefix; re-read every object.

  python upload_caches.py CACHES_DIR ARM_DIR OUT_MANIFEST
Run from a checkout whose bucket routes include cw-rno2a. Fails if any destination object already exists.
"""
import hashlib, json, sys
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from build_arm import S3


def main(caches: Path, arm: Path, out: Path):
    files = {f"{S3}/caches/{p.relative_to(caches).as_posix()}": p
             for p in sorted(caches.rglob("*")) if p.is_file() and p.name != "readback.json"}
    files[f"{S3}/cache_catalog.json"] = arm / "cache_catalog.json"
    objects = {}
    for uri, path in files.items():
        data = path.read_bytes()
        fs, key = filesystem_for(uri)
        if fs.exists(key):
            raise FileExistsError(uri)
        fs.pipe_file(key, data)
        assert fs.cat_file(key) == data, uri
        objects[uri] = hashlib.sha256(data).hexdigest()
        print(uri, len(data), flush=True)
    out.write_text(json.dumps({"objects": objects, "count": len(objects)}, indent=1) + "\n")
    print(len(objects), "objects uploaded and verified; manifest", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
