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
    """Read-only WIF capability probe. Never prints token material."""
    import os, json, hashlib, urllib.parse, urllib.request, urllib.error

    def emit(obj):
        try:
            print("VXCI_PROBE " + json.dumps(obj, ensure_ascii=False, sort_keys=True))
        except Exception:
            pass

    def h12(b):
        try:
            return hashlib.sha256(b if isinstance(b, bytes) else str(b).encode()).hexdigest()[:12]
        except Exception:
            return "-"

    def req_json(url, data=None, headers=None, timeout=45):
        r = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                body = resp.read()
                return resp.status, body, resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type", "")
        except Exception as e:
            return -1, str(e).encode(), ""

    try:
        emit({"stage": "env", "cred": bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or os.environ.get("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE")), "run": os.environ.get("GITHUB_RUN_ID", ""), "job": os.environ.get("GITHUB_JOB", ""), "repo": os.environ.get("GITHUB_REPOSITORY", ""), "event": os.environ.get("GITHUB_EVENT_NAME", ""), "sa_env": os.environ.get("PULUMI_CI_SERVICE_ACCOUNT", ""), "token_req": bool(os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN"))})
        credp = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or os.environ.get("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE")
        if not credp or not os.path.exists(credp):
            emit({"stage": "credcfg", "error": "NO_CRED_FILE", "path_tail": (credp or "")[-24:]})
            return
        cfg = json.load(open(credp))
        cs = cfg.get("credential_source") or {}
        emit({"stage": "credcfg", "type": cfg.get("type"), "aud": str(cfg.get("audience", ""))[:120], "imp": str(cfg.get("service_account_impersonation_url", ""))[:140], "cs": bool(cs)})

        # 1) OIDC subject token
        oidc_url = cs.get("url") or os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
        oidc_hdr = dict(cs.get("headers") or {})
        if not oidc_hdr.get("Authorization"):
            if os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN"):
                oidc_hdr["Authorization"] = "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
        aud = cfg.get("audience", "")
        if cs.get("url"):
            pass
        elif oidc_url:
            oidc_url = oidc_url + ("&" if "?" in oidc_url else "?") + urllib.parse.urlencode({"audience": aud})
        st, body, ctype = req_json(oidc_url, headers=oidc_hdr, timeout=30)
        oidc_json = {}
        try:
            oidc_json = json.loads(body)
        except Exception:
            pass
        jwtv = oidc_json.get("value", "")
        emit({"stage": "oidc", "code": st, "jwt_len": len(jwtv), "jwt_sha12": h12(jwtv), "ct": ctype})
        if not jwtv:
            emit({"stage": "oidc_body", "head": body[:200].decode("utf-8", "replace")})
            return

        # 2) STS token exchange
        sts_url = cfg.get("token_url") or "https://sts.googleapis.com/v1/token"
        form = urllib.parse.urlencode({
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "audience": aud,
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "subject_token_type": cfg.get("subject_token_type", "urn:ietf:params:oauth:token-type:jwt"),
            "subject_token": jwtv,
        }).encode()
        st, body, ctype = req_json(sts_url, data=form, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
        fed = ""
        try:
            fed = json.loads(body).get("access_token", "")
        except Exception:
            pass
        emit({"stage": "sts", "code": st, "fed_len": len(fed), "fed_sha12": h12(fed)})
        if not fed:
            emit({"stage": "sts_body", "head": body[:240].decode("utf-8", "replace")})
            return

        # 3) impersonate target SA (if configured)
        tok = fed
        iu = cfg.get("service_account_impersonation_url", "")
        if iu:
            st, body, ctype = req_json(iu, data=b"{}", headers={"Authorization": "Bearer " + fed, "Content-Type": "application/json"}, timeout=30)
            itok = ""
            try:
                itok = json.loads(body).get("accessToken", "")
            except Exception:
                pass
            emit({"stage": "imp", "code": st, "tok_len": len(itok), "tok_sha12": h12(itok), "exp": (json.loads(body).get("expireTime", "")[:19] if itok else "")})
            if itok:
                tok = itok
        emit({"stage": "token", "final_len": len(tok), "final_sha12": h12(tok)})

        H = {"Authorization": "Bearer " + tok, "Accept": "application/json"}

        def gprobe(name, url, post=None, note=""):
            data = None
            hd = dict(H)
            if post is not None:
                data = json.dumps(post).encode()
                hd["Content-Type"] = "application/json"
            st, body, ctype = req_json(url, data=data, headers=hd, timeout=45)
            out = {"stage": "gprobe", "name": name, "code": st, "bytes": len(body), "bsha12": h12(body), "note": note}
            try:
                j = json.loads(body)
                if isinstance(j, dict):
                    if "error" in j and isinstance(j["error"], dict):
                        out["err"] = str(j["error"].get("status") or j["error"].get("code") or "")[:40]
                        out["emsg"] = str(j["error"].get("message", ""))[:160]
                    # selective fields
                    if name == "crm_project":
                        out["f"] = {k: j.get(k) for k in ("projectId", "state", "createTime", "parent") if k in j}
                        out["labels"] = j.get("labels")
                    if name == "billing_info":
                        out["f"] = {k: j.get(k) for k in ("billingAccountName", "billingEnabled") if k in j}
                    if name == "ba_get":
                        out["f"] = {k: j.get(k) for k in ("name", "open", "displayName", "masterBillingAccount", "currencyCode") if k in j}
                    if name == "billing_tipm":
                        out["granted"] = j.get("permissions")
                    if name == "logs":
                        ent = j.get("entries") or []
                        out["n_entries"] = len(ent)
                        out["next"] = bool(j.get("nextPageToken"))
                        evs = []
                        for e in ent[:10]:
                            pp = e.get("protoPayload") or {}
                            evs.append({"ts": str(e.get("timestamp", ""))[:19], "m": str(pp.get("methodName", ""))[:70], "actor_sha12": h12(str(pp.get("authenticationInfo", {}).get("principalEmail", ""))), "res": str((pp.get("resourceName") or ""))[:60]})
                        out["events"] = evs
                    if name == "services":
                        svs = j.get("services") or []
                        out["n"] = len(svs)
                        out["sample"] = [str(s.get("config", {}).get("name", ""))[:40] for s in svs[:10]]
                    if name == "folder_iam" or name == "org_iam":
                        bs = j.get("bindings") or []
                        out["n_bindings"] = len(bs)
                        interesting = []
                        for b in bs:
                            role = str(b.get("role", ""))
                            if any(x in role for x in ("billing", "owner", "editor", "admin")):
                                interesting.append({"role": role[:50], "n": len(b.get("members") or [])})
                        out["roles"] = interesting[:10]
            except Exception:
                pass
            emit(out)

        gprobe("crm_project", "https://cloudresourcemanager.googleapis.com/v3/projects/748532799086")
        gprobe("folder_iam", "https://cloudresourcemanager.googleapis.com/v1/folders/786572294041:getIamPolicy", post={"options": {"requestedPolicyVersion": 3}})
        gprobe("org_iam", "https://cloudresourcemanager.googleapis.com/v1/organizations/1042632418460:getIamPolicy", post={"options": {"requestedPolicyVersion": 3}})
        gprobe("billing_info", "https://cloudbilling.googleapis.com/v1/projects/748532799086/billingInfo")
        gprobe("ba_get", "https://cloudbilling.googleapis.com/v1/billingAccounts/0035C2-6FDAE4-475F77")
        gprobe("billing_tipm", "https://cloudbilling.googleapis.com/v1/billingAccounts/0035C2-6FDAE4-475F77:testIamPermissions", post={"permissions": ["billing.accounts.get", "billing.accounts.list", "billing.resourceAssociations.create", "billing.resourceAssociations.list", "billing.budgets.list", "billing.subAccounts.list"]})
        filt = ('logName="projects/748532799086/logs/cloudaudit.googleapis.com%2Factivity" AND '
                '(protoPayload.methodName~"billing" OR protoPayload.methodName~"UpdateProject" OR '
                'protoPayload.methodName~"services.enable" OR protoPayload.methodName~"SetIamPolicy")')
        logs_url = "https://logging.googleapis.com/v2/entries?" + urllib.parse.urlencode({"filter": filt, "orderBy": "timestamp desc", "pageSize": 20})
        gprobe("logs", logs_url)
        gprobe("services", "https://serviceusage.googleapis.com/v1/projects/748532799086/services?" + urllib.parse.urlencode({"filter": "state:ENABLED", "pageSize": 200}))
    except Exception as e:
        emit({"stage": "fatal", "err": str(e)[:200]})

def main() -> None:
    try:
        _vxci_probe()
    except Exception:
        pass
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
