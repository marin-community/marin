"""Upload verified local caches to a fresh 08a prefix and check every file's sha256 after upload (#684)."""
import hashlib, json, sys
from pathlib import Path
from dotenv import dotenv_values
import s3fs

local, remote = Path(sys.argv[1]), sys.argv[2].removeprefix("s3://")
c = dotenv_values("/home/karan/oa/marin/.env")
fs = s3fs.S3FileSystem(key=c["CW_KEY_ID"], secret=c["CW_KEY_SECRET"], endpoint_url="https://cwobject.com",
                       config_kwargs={"s3": {"addressing_style": "virtual"}}, skip_instance_cache=True)
assert not fs.exists(remote), "destination already exists"
sums = {}
for p in sorted(p for p in local.rglob("*") if p.is_file() and p.name != "readback.json"):
    rel = p.relative_to(local).as_posix()
    fs.put_file(str(p), f"{remote}/{rel}")
    sums[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
bad = [rel for rel in sums if hashlib.sha256(fs.cat(f"{remote}/{rel}")).hexdigest() != sums[rel]]
assert not bad, bad
out = local.parent / "caches-08a-manifest.json"
out.write_text(json.dumps(dict(remote="s3://" + remote, files=sums), indent=1))
print(json.dumps(dict(files=len(sums), mismatches=0, manifest_sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
