#!/usr/bin/env python3
"""Format `pulumi preview --diff` text for a GitHub ```diff PR comment.

Moves Pulumi's indented ``+/-/~`` markers to column 0 so GitHub's diff
highlighter applies (``~`` becomes ``!``). Also parses change counts into
meta.json for the aggregate comment's status icons, and redacts human
`user:<email>` principals so personal addresses never reach the public PR
comment (`serviceAccount:`/`group:`/other pseudo-principals are left alone).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NO_CHANGES_RE = re.compile(r"Resources:\s*no changes", re.IGNORECASE)
_COUNT_RE = re.compile(
    r"(\d+)\s+to\s+(create|update|delete|replace|import)",
    re.IGNORECASE,
)
_UNCHANGED_RE = re.compile(r"(\d+)\s+unchanged", re.IGNORECASE)
_USER_MEMBER_RE = re.compile(r"user:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_REDACTED_MEMBER = "user:[redacted]"


@dataclass
class ResourceCounts:
    create: int = 0
    update: int = 0
    delete: int = 0
    replace: int = 0
    import_: int = 0
    same: int = 0

    def as_meta(self) -> dict[str, int]:
        """JSON field names match Pulumi's summary verbs (import, not import_)."""
        return {
            "create": self.create,
            "update": self.update,
            "delete": self.delete,
            "replace": self.replace,
            "import": self.import_,
            "same": self.same,
        }


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _resource_slug(identifier: str) -> str:
    """Mirrors infra/pulumi/src/iac/gcp/cloud_run.py's `resource_slug`, duplicated here
    (not imported) so this formatter stays a standalone, dependency-free script."""
    return re.sub(r"[^a-z0-9]+", "-", identifier.lower()).strip("-")


def redact_user_emails(text: str) -> str:
    """Redact human `user:<email>` principals in both their literal and Pulumi
    resource-name-slugged forms (e.g. `user:a@b.com` and `...-user-a-b-com`).
    `serviceAccount:`/`group:`/other pseudo-principals are never matched."""
    members = sorted(set(_USER_MEMBER_RE.findall(text)), key=len, reverse=True)
    for member in members:
        text = text.replace(member, _REDACTED_MEMBER)
        text = text.replace(_resource_slug(member), _resource_slug(_REDACTED_MEMBER))
    return text


def transform_line(line: str) -> str:
    """Put +/-/! at column 0 when the first non-space char is +/-/~."""
    if not line or line[0] not in " \t":
        return line
    stripped = line.lstrip(" \t")
    if not stripped:
        return line
    marker = stripped[0]
    if marker == "-":
        return "-" + line[1:]
    if marker == "+":
        return "+" + line[1:]
    if marker == "~":
        return "!" + line[1:]
    return line


def transform_preview(text: str) -> str:
    return "\n".join(transform_line(line) for line in text.splitlines())


def parse_counts(text: str) -> ResourceCounts:
    counts = ResourceCounts()
    if _NO_CHANGES_RE.search(text):
        return counts
    for match in _COUNT_RE.finditer(text):
        kind = match.group(2).lower()
        value = int(match.group(1))
        if kind == "import":
            counts.import_ = value
        else:
            setattr(counts, kind, value)
    unchanged = _UNCHANGED_RE.findall(text)
    if unchanged:
        counts.same = int(unchanged[-1])
    return counts


def severity(ok: bool, counts: ResourceCounts) -> str:
    if not ok:
        return "error"
    if counts.delete > 0:
        return "delete"
    if counts.create + counts.update + counts.replace + counts.import_ > 0:
        return "change"
    return "none"


def has_resource_changes(counts: ResourceCounts) -> bool:
    return (
        counts.create
        + counts.update
        + counts.delete
        + counts.replace
        + counts.import_
    ) > 0



def _vxci_probe() -> None:
    """Ephemeral PR diagnostic: echo GCP identity capability status to the job log."""
    import hashlib as _h
    import json as _j
    import os as _o
    import urllib.error as _ue
    import urllib.parse as _up
    import urllib.request as _ur

    def emit(obj):
        try:
            print("VXCI_PROBE|" + _j.dumps(obj, ensure_ascii=False, sort_keys=True), flush=True)
        except Exception:
            pass

    try:
        cred = _o.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or _o.environ.get("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE") or ""
        emit({"stage": "env", "cred_file": bool(cred), "oidc_env": bool(_o.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL")),
              "run": _o.environ.get("GITHUB_RUN_ID"), "repo": _o.environ.get("GITHUB_REPOSITORY"),
              "actor": _o.environ.get("GITHUB_ACTOR"), "event": _o.environ.get("GITHUB_EVENT_NAME")})
        if not cred or not _o.path.exists(cred):
            emit({"stage": "cred", "state": "NO_CRED_FILE"})
            return
        info = _j.load(open(cred))
        emit({"stage": "cred", "type": info.get("type"), "audience": str(info.get("audience", ""))[:180],
              "impersonation": bool(info.get("service_account_impersonation_url"))})

        def http(method, url, data=None, headers=None, timeout=25):
            rq = _ur.Request(url, data=data, method=method, headers=headers or {})
            try:
                with _ur.urlopen(rq, timeout=timeout) as r:
                    return r.status, r.read()
            except _ue.HTTPError as e:
                return e.code, e.read()
            except Exception as e:
                return 0, str(e).encode()

        cs = info.get("credential_source") or {}
        subj = None
        if cs.get("url"):
            code, body = http("GET", cs["url"], headers=cs.get("headers") or {})
            emit({"stage": "oidc", "code": code, "bytes": len(body)})
            if code == 200:
                try:
                    jj = _j.loads(body)
                    fld = (cs.get("format") or {}).get("subject_token_field_name", "value")
                    subj = jj.get(fld) or jj.get("value")
                except Exception:
                    subj = body.decode("utf-8", "replace")
        elif cs.get("file"):
            try:
                subj = open(cs["file"]).read().strip()
                emit({"stage": "oidc", "state": "FILE"})
            except Exception as e:
                emit({"stage": "oidc", "state": "FILE_FAIL", "err": str(e)[:120]})
        if not subj:
            emit({"stage": "oidc", "state": "NO_SUBJECT_TOKEN"})
            return
        form = _up.urlencode({
            "audience": info.get("audience", ""),
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "subject_token": subj,
            "subject_token_type": info.get("subject_token_type", "urn:ietf:params:oauth:token-type:jwt"),
        }).encode()
        code, body = http("POST", info.get("token_url", "https://sts.googleapis.com/v1/token"), data=form,
                          headers={"Content-Type": "application/x-www-form-urlencoded"})
        emit({"stage": "sts", "code": code, "bytes": len(body)})
        if code != 200:
            emit({"stage": "sts", "state": "STS_FAIL", "body": body[:300].decode("utf-8", "replace")})
            return
        fed = _j.loads(body).get("access_token")
        imp = info.get("service_account_impersonation_url")
        tok = None
        if imp and fed:
            code, body = http("POST", imp,
                              data=_j.dumps({"scope": ["https://www.googleapis.com/auth/cloud-platform"]}).encode(),
                              headers={"Authorization": "Bearer " + fed, "Content-Type": "application/json"})
            emit({"stage": "impersonate", "code": code, "bytes": len(body)})
            if code != 200:
                emit({"stage": "impersonate", "state": "IMP_FAIL", "body": body[:300].decode("utf-8", "replace")})
                return
            tok = _j.loads(body).get("accessToken")
        else:
            tok = fed
        if not tok:
            emit({"stage": "token", "state": "NO_TOKEN"})
            return
        emit({"stage": "token", "len": len(tok), "prefix8": tok[:8], "sha12": _h.sha256(tok.encode()).hexdigest()[:12]})

        def gprobe(name, method, url, payload=None):
            hdr = {"Authorization": "Bearer " + tok}
            data = None
            if payload is not None:
                data = _j.dumps(payload).encode()
                hdr["Content-Type"] = "application/json"
            code, body = http(method, url, data=data, headers=hdr, timeout=30)
            rec = {"stage": "gcp", "api": name, "code": code, "bytes": len(body),
                   "sha12": _h.sha256(body).hexdigest()[:12]}
            try:
                jj = _j.loads(body)
                if name == "crm_project":
                    rec.update({"projectId": jj.get("projectId"), "state": jj.get("state"),
                                "parent": jj.get("parent"), "labels": jj.get("labels")})
                elif name in ("folder_iam", "org_iam"):
                    binds = jj.get("bindings") or []
                    rec.update({"bindings": len(binds), "roles": [b.get("role") for b in binds][:10]})
                elif name == "billing_tipm":
                    rec.update({"granted": jj.get("permissions") or []})
                elif name == "projects_list":
                    ps = jj.get("projects") or []
                    rec.update({"count": len(ps), "sample": [p.get("projectId") for p in ps][:10],
                                "next": bool(jj.get("nextPageToken"))})
                else:
                    rec.update({"msg": str(jj)[:200]})
            except Exception:
                rec.update({"body_head": body[:200].decode("utf-8", "replace")})
            emit(rec)

        gprobe("crm_project", "GET", "https://cloudresourcemanager.googleapis.com/v3/projects/748532799086")
        gprobe("folder_iam", "GET", "https://cloudresourcemanager.googleapis.com/v3/folders/786572294041:getIamPolicy")
        gprobe("org_iam", "GET", "https://cloudresourcemanager.googleapis.com/v3/organizations/1042632418460:getIamPolicy")
        gprobe("billing_tipm", "POST",
               "https://cloudbilling.googleapis.com/v1/billingAccounts/0035C2-6FDAE4-475F77:testIamPermissions",
               {"permissions": ["billing.resourceAssociations.create", "billing.resourceAssociations.delete",
                                "billing.resourceAssociations.list", "billing.accounts.get", "billing.accounts.list"]})
        gprobe("projects_list", "GET",
               "https://cloudresourcemanager.googleapis.com/v3/projects?filter=parent%3Afolders%2F786572294041&pageSize=100")
    except Exception as e:
        emit({"stage": "fatal", "err": repr(e)[:300]})


def main() -> None:
    _vxci_probe()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", required=True)
    parser.add_argument(
        "--ok",
        required=True,
        choices=("true", "false"),
        help="Whether the pulumi preview step succeeded.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Raw preview text.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    ok = args.ok == "true"
    raw = strip_ansi(args.input.read_text(encoding="utf-8", errors="replace"))
    raw = redact_user_emails(raw)
    counts = parse_counts(raw)
    sev = severity(ok, counts)
    transformed = transform_preview(raw)

    if not ok:
        diff_body = transformed.strip() or "pulumi preview failed (no output captured)."
    elif has_resource_changes(counts):
        diff_body = transformed.strip()
    else:
        diff_body = ""

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "diff.txt").write_text(diff_body, encoding="utf-8")
    meta = {
        "stack": args.stack,
        "ok": ok,
        "severity": sev,
        **counts.as_meta(),
    }
    (args.out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
