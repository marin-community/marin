"""Preflight, stage and submit the MRCR real-trace job once, only with valid SUBMIT-GO and CPU-CLEAR receipts.

  python submit.py plan     write <launch>/plan.json for review (no cluster or S3 writes)
  python submit.py check    preflight only (job absent, output empty, assets present, token available)
  python submit.py submit   verify receipts, stage the trace packet, re-check, submit
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCH = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pillar2/launch")
PACKET = LAUNCH / "packet"
BASE_PACKET = Path("/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pilot-100-453456e333d0d21e")
WT_DIR = Path("/mnt/storage/karan-scratchpad/task-openweight-sft-data/wt-a17f64eb")
CONFIG = WT_DIR / "lib/iris/config/cw-rno2a.yaml"
JOB_NAME = "mrcr-real-trace-run1c"  # run1 (secrets read from env) and run1b (S3 endpoint clash in pod) failed at startup
LAUNCH_FILES = ("submit.py", "transport.py")
sys.path.insert(0, str(HERE))
from transport import BASE_ASSETS, BASE_CONTENT, TRACE_ASSETS, digest, entries  # noqa: E402

OUTPUT = "s3://marin-rno2a/tmp/ttl=30d/mrcr-real-trace/run1"
RESOURCES = dict(cpu=4, ram="16GiB", disk="32GiB", gpu=0, preemptible=False, timeout_hours=14,
                 max_retries_failure=0, max_retries_preemption=0, existing_job_policy="ERROR", secrets="ISOLATE")


def cw_env():
    from dotenv import dotenv_values
    creds = dotenv_values("/home/karan/oa/marin/.env")
    return creds["CW_KEY_ID"], creds["CW_KEY_SECRET"]


def cw_fs():
    import fsspec
    key, secret = cw_env()
    return fsspec.filesystem("s3", key=key, secret=secret, client_kwargs={"endpoint_url": "https://cwobject.com"},
                             config_kwargs={"s3": {"addressing_style": "virtual"}})


def glm_token():
    tok = os.environ.get("GLM_BULK_TOKEN", "").strip()
    if tok:
        return tok
    res = subprocess.run(["gcloud", "secrets", "versions", "access", "latest", "--project=hai-gcp-models",
                          "--secret=GLM_BULK_TOKEN"], capture_output=True, text=True, check=False, timeout=60)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("GLM_BULK_TOKEN unavailable")
    return res.stdout.strip()


def trace_content():
    return sha256((PACKET / "SHA256SUMS").read_bytes()).hexdigest()


def write_plan():
    content = trace_content()
    for checksum, name in entries((PACKET / "SHA256SUMS").read_bytes(), content):
        if digest(PACKET / name) != checksum:
            raise ValueError("Packet file changed: " + name)
    plan = dict(job_name=JOB_NAME, cluster="cw-rno2a", config=str(CONFIG), output=OUTPUT,
                trace_content=content, trace_assets=TRACE_ASSETS + content,
                base_content=BASE_CONTENT, base_assets=BASE_ASSETS, resources=RESOURCES,
                launch_files={n: digest(HERE / n) for n in LAUNCH_FILES},
                client_revision=subprocess.check_output(["git", "-C", str(WT_DIR), "rev-parse", "HEAD"], text=True).strip())
    (LAUNCH / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps(dict(plan_sha256=digest(LAUNCH / "plan.json"), trace_content=content)))


def approve():
    plan = json.loads((LAUNCH / "plan.json").read_bytes())
    plan_sha = digest(LAUNCH / "plan.json")
    now = datetime.datetime.now(datetime.UTC)
    prior = None
    for name, decision, link in (("RINGTAIL-SUBMIT-GO.json", "SUBMIT-GO", None),
                                 ("CPU-CLEAR.json", "CLEAR", "ringtail_submit_go_sha256")):
        record = json.loads((LAUNCH / name).read_bytes())
        if record.get("decision") != decision or record.get("plan_sha256") != plan_sha:
            raise ValueError(f"{name} does not authorize this plan")
        if link and record.get(link) != prior:
            raise ValueError("CLEAR references another SUBMIT-GO")
        if datetime.datetime.fromisoformat(record["expires_utc"].replace("Z", "+00:00")) <= now:
            raise ValueError(f"{name} expired")
        prior = digest(LAUNCH / name)
    if plan["trace_content"] != trace_content():
        raise ValueError("Packet changed after plan")
    for checksum, name in entries((PACKET / "SHA256SUMS").read_bytes(), plan["trace_content"]):
        if digest(PACKET / name) != checksum:
            raise ValueError("Packet file changed: " + name)
    if any(digest(HERE / n) != h for n, h in plan["launch_files"].items()):
        raise ValueError("Launch files changed")
    if subprocess.check_output(["git", "-C", str(WT_DIR), "rev-parse", "HEAD"], text=True).strip() != plan["client_revision"]:
        raise ValueError("Submit client revision changed")
    return plan


def preflight(fs, *, staged=False):
    res = subprocess.run([str(WT_DIR / ".venv/bin/iris"), "--config", str(CONFIG), "job", "list", "--prefix", "/karan/" + JOB_NAME],
                         capture_output=True, text=True, cwd=str(WT_DIR), check=False, timeout=180)
    if res.returncode != 0:
        raise RuntimeError("iris job list failed")
    if JOB_NAME in res.stdout:
        raise RuntimeError("Job already exists")
    if fs.exists(OUTPUT) and fs.find(OUTPUT):
        raise RuntimeError("Output prefix is not empty")
    base = (BASE_PACKET / "SHA256SUMS").read_bytes()
    for checksum, name in entries(base, BASE_CONTENT):  # base packet staged earlier; the job re-hashes every byte
        if fs.size(f"{BASE_ASSETS}/{name}") != (BASE_PACKET / name).stat().st_size:
            raise RuntimeError("Base asset missing or wrong size: " + name)
    if staged:
        for checksum, name in entries((PACKET / "SHA256SUMS").read_bytes(), trace_content()):
            with fs.open(f"{TRACE_ASSETS}{trace_content()}/{name}", "rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != checksum:
                    raise RuntimeError("Staged trace asset mismatch: " + name)
    glm_token()
    print(json.dumps(dict(preflight="OK", job=JOB_NAME, output=OUTPUT, staged=staged)))


def stage(fs):
    content = trace_content()
    for checksum, name in entries((PACKET / "SHA256SUMS").read_bytes(), content):
        obj = f"{TRACE_ASSETS}{content}/{name}"
        if fs.exists(obj):
            with fs.open(obj, "rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError("Conflicting staged object: " + name)
            continue
        with (PACKET / name).open("rb") as src, fs.open(obj, "xb") as out:
            shutil.copyfileobj(src, out, 1024 * 1024)


def remote_entry(bootstrap, base_manifest, trace_manifest, content):
    scope = {"__name__": "mrcr_real_trace_transport"}
    exec(compile(bootstrap, "transport.py", "exec"), scope)
    return scope["run_remote"](base_manifest, trace_manifest, content)


def submit():
    plan = approve()
    fs = cw_fs()
    preflight(fs)
    stage(fs)
    preflight(fs, staged=True)
    plan = approve()
    key, secret = cw_env()
    secrets = {"GLM_BULK_TOKEN": glm_token(), "CW_KEY_ID": key, "CW_KEY_SECRET": secret}
    from fray.iris_backend import convert_constraints, convert_environment, convert_resources
    from fray.types import ResourceConfig, create_environment
    from iris.cli.connect import open_iris_client
    from iris.cluster.types import Entrypoint
    from iris.rpc import job_pb2
    from rigging.secrets import SecretBehavior
    from rigging.timing import Duration
    os.chdir(WT_DIR)
    r = plan["resources"]
    resources = ResourceConfig.with_cpu(cpu=r["cpu"], ram=r["ram"], disk=r["disk"], preemptible=r["preemptible"])
    variables = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    environment = create_environment(workspace=str(WT_DIR), extras=["cpu"], env_vars=variables, secrets=secrets,
                                     secret_behavior=SecretBehavior.ISOLATE)
    base_manifest = (BASE_PACKET / "SHA256SUMS").read_bytes()
    trace_manifest = (PACKET / "SHA256SUMS").read_bytes()
    with open_iris_client(config_file=CONFIG, workspace=WT_DIR) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(remote_entry, (PACKET / "transport.py").read_bytes(), base_manifest,
                                                trace_manifest, plan["trace_content"]),
            name=JOB_NAME, resources=convert_resources(resources), environment=convert_environment(environment),
            constraints=convert_constraints(resources), timeout=Duration.from_hours(r["timeout_hours"]),
            scheduling_timeout=Duration.from_hours(1), max_retries_failure=0, max_retries_preemption=0,
            existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR, priority_band=job_pb2.PRIORITY_BAND_PRODUCTION)
        print(json.dumps({"job": str(job.job_id), "gpu": 0, "trace_content": plan["trace_content"]}))


if __name__ == "__main__":
    {"plan": write_plan, "check": lambda: preflight(cw_fs()), "submit": submit}[sys.argv[1]]()
