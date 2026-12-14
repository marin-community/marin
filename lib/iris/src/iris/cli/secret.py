# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenBao task secret management CLI helpers (`iris secret`).

Provides a first-class workflow for authenticating to OpenBao and managing KV v2
secrets under ``secret/tasks/users/<email>/<name>`` and
``secret/tasks/teams/<group>/<name>`` for use with ``iris job run --secret-ref``.

Once authenticated via ``iris secret login``, ``put``, ``list``, and ``delete``
talk directly to OpenBao over HTTPS via :mod:`rigging.openbao` without invoking
the ``bao`` binary. Secret values and tokens are never logged or printed.
"""

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import click
from rigging.openbao import (
    OpenBaoError,
    infer_openbao_token_user,
    kv_v2_delete_metadata,
    kv_v2_list,
    kv_v2_read,
    kv_v2_write,
    lookup_self_token,
    validate_openbao_addr,
)
from rigging.openbao_secrets import (
    TASK_TEAMS_REF_PREFIX,
    TASK_USER_ME_PREFIX,
    TASK_USERS_REF_PREFIX,
    validate_openbao_user_segment,
    validate_secret_group,
    validate_secret_ref,
)
from rigging.secrets import (
    FILE_SCHEME,
    SecretResolutionError,
    is_secret_reference,
    resolve_secret_spec,
    validate_secret_name,
)
from tabulate import tabulate

BAO_ADDR_ENV = "BAO_ADDR"
BAO_TOKEN_ENV = "BAO_TOKEN"
DEFAULT_OPENBAO_HUMAN_ROLE = "human-s3"
OPENBAO_TOKEN_FILE = Path("~/.vault-token")

_MAX_LIST_DEPTH = 8
_CMDLINE_SECRET_WARNING = (
    "Warning: passing secret values on the command line can expose them in shell history. "
    "Prefer interactive prompts, --from-file, --stdin, or KEY file:/path."
)


def _cluster_flag(ctx: click.Context) -> str:
    obj = ctx.obj or {}
    cluster_name = obj.get("cluster_name")
    if isinstance(cluster_name, str) and cluster_name and cluster_name != "default":
        return f"--cluster={cluster_name}"
    return "--cluster=<cluster>"


def _login_command_hint(ctx: click.Context) -> str:
    return f"iris {_cluster_flag(ctx)} secret login"


def _resolve_openbao_addr(ctx: click.Context) -> str:
    obj = ctx.obj or {}
    explicit = obj.get("openbao_addr")
    if isinstance(explicit, str) and explicit.strip():
        raw_addr = explicit.strip()
    elif env_addr := os.environ.get(BAO_ADDR_ENV, "").strip():
        raw_addr = env_addr
    else:
        config = obj.get("config")
        config_addr = config.auth.openbao_api_addr if config is not None and config.auth is not None else ""
        if config_addr:
            raw_addr = config_addr
        elif config is not None:
            cluster_name = obj.get("cluster_name") or config.name or "selected"
            raise click.ClickException(
                f"Cluster {cluster_name!r} does not configure auth.openbao_api_addr. "
                f"Pass --openbao-addr or set {BAO_ADDR_ENV}."
            )
        else:
            raise click.ClickException(
                "No OpenBao address configured. Pass --cluster=<cluster> "
                f"(for example, --cluster=marin), --openbao-addr, or set {BAO_ADDR_ENV}."
            )

    try:
        return validate_openbao_addr(raw_addr)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None


def _resolve_openbao_token(ctx: click.Context) -> str:
    env_token = os.environ.get(BAO_TOKEN_ENV, "").strip()
    if env_token:
        return env_token

    token_path = OPENBAO_TOKEN_FILE.expanduser()
    if token_path.exists():
        try:
            file_token = token_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise click.ClickException(f"Could not read OpenBao token file {token_path}.") from None
        if file_token:
            return file_token

    raise click.ClickException(
        f"Not logged in to OpenBao (no {BAO_TOKEN_ENV} or {OPENBAO_TOKEN_FILE}). " f"Run `{_login_command_hint(ctx)}`."
    )


def _translate_openbao_error(ctx: click.Context, exc: OpenBaoError, *, target: str) -> click.ClickException:
    if exc.status_code == 403:
        return click.ClickException(
            f"OpenBao permission denied for {target}. If your token expired, run `{_login_command_hint(ctx)}`."
        )
    return click.ClickException(str(exc))


def _resolve_user_identity(
    ctx: click.Context,
    bao_addr: str,
    token: str,
    explicit_user: str | None,
) -> tuple[str, bool]:
    """Return ``(owner_email, is_self)`` for user-scoped secrets."""
    if explicit_user is not None:
        try:
            owner = validate_openbao_user_segment(explicit_user)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
        if owner == "me":
            raise click.UsageError("--user must be a concrete user identity, not 'me'.")
        return owner, False

    try:
        token_info = lookup_self_token(bao_addr, token)
    except OpenBaoError as exc:
        if exc.status_code == 403:
            raise click.ClickException(
                f"OpenBao token is invalid or expired. Run `{_login_command_hint(ctx)}`."
            ) from None
        raise click.ClickException(str(exc)) from None

    inferred = infer_openbao_token_user(token_info)
    if inferred is None:
        raise click.ClickException(
            "Could not infer your OpenBao user email from the active token. "
            f"Pass --user <email> or run `{_login_command_hint(ctx)}`."
        )
    try:
        owner = validate_openbao_user_segment(inferred)
    except ValueError as exc:
        raise click.ClickException(
            f"Inferred OpenBao user {inferred!r} is not a valid path segment ({exc}). Pass --user <email>."
        ) from None
    return owner, True


def _resolve_secret_scope(
    ctx: click.Context,
    bao_addr: str,
    token: str,
    *,
    team: str | None,
    user: str | None,
) -> tuple[str, str]:
    """Return ``(kv_prefix_with_mount, display_ref_prefix)`` for user or team secrets."""
    if team is not None and user is not None:
        raise click.UsageError("Cannot combine --team and --user.")
    if team is not None:
        try:
            validated_team = validate_secret_group(team)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
        prefix = f"{TASK_TEAMS_REF_PREFIX}{validated_team}/"
        return prefix, prefix

    owner, is_self = _resolve_user_identity(ctx, bao_addr, token, user)
    full_prefix = f"{TASK_USERS_REF_PREFIX}{owner}/"
    display_prefix = TASK_USER_ME_PREFIX if is_self else full_prefix
    return full_prefix, display_prefix


def _resolve_target_ref(
    ctx: click.Context,
    bao_addr: str,
    token: str,
    *,
    name: str,
    team: str | None,
    user: str | None,
) -> tuple[str, str]:
    """Return ``(full_ref, job_ref)`` after validating the full OpenBao secret ref."""
    full_prefix, display_prefix = _resolve_secret_scope(ctx, bao_addr, token, team=team, user=user)
    try:
        full_ref = validate_secret_ref(f"{full_prefix}{name}")
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    return full_ref, f"{display_prefix}{name}"


def _validate_key(key: str) -> str:
    try:
        validate_secret_name(key)
    except ValueError as exc:
        raise click.UsageError(f"Invalid secret key {key!r}: {exc}") from None
    return key


def _add_secret_entry(entries: dict[str, str], key: str, value: str) -> None:
    _validate_key(key)
    if key in entries:
        raise click.UsageError(f"Duplicate secret key {key!r}.")
    if not value:
        raise click.ClickException(f"Secret value for {key!r} is empty.")
    entries[key] = value


def _read_secret_file(key: str, raw_path: str) -> str:
    path = Path(raw_path).expanduser()
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise click.ClickException(f"Secret file for {key!r} does not exist: {path}") from None
    except (OSError, UnicodeError):
        raise click.ClickException(f"Could not read secret file for {key!r}: {path}") from None


def _resolve_source_reference(key: str, source: str) -> str:
    normalized = source
    if source.startswith(FILE_SCHEME):
        raw_path = source.removeprefix(FILE_SCHEME)
        if raw_path:
            normalized = f"{FILE_SCHEME}{Path(raw_path).expanduser()}"
    try:
        return resolve_secret_spec(normalized).value
    except SecretResolutionError as exc:
        raise click.ClickException(f"Could not resolve secret {key!r}: {exc}") from None


def _parse_put_entries(
    raw_entries: Sequence[str],
    from_files: Sequence[str],
    stdin_key: str | None,
) -> dict[str, str]:
    parsed: dict[str, str] = {}
    warned_cmdline = False

    idx = 0
    while idx < len(raw_entries):
        item = raw_entries[idx]
        if "=" in item:
            key, value = item.split("=", 1)
            if not warned_cmdline:
                click.echo(_CMDLINE_SECRET_WARNING, err=True)
                warned_cmdline = True
            _add_secret_entry(parsed, key, value)
            idx += 1
        elif idx + 1 < len(raw_entries) and is_secret_reference(raw_entries[idx + 1]):
            key = _validate_key(item)
            value = _resolve_source_reference(key, raw_entries[idx + 1])
            _add_secret_entry(parsed, key, value)
            idx += 2
        else:
            if is_secret_reference(item):
                raise click.UsageError(f"Unexpected secret source {item!r} without a preceding KEY name.")
            key = _validate_key(item)
            value = click.prompt(f"Value for {key}", hide_input=True).strip()
            _add_secret_entry(parsed, key, value)
            idx += 1

    for spec in from_files:
        if "=" not in spec:
            raise click.UsageError(f"--from-file expects KEY=PATH, got {spec!r}.")
        key, raw_path = spec.split("=", 1)
        if not raw_path:
            raise click.UsageError(f"--from-file for {key!r} requires a non-empty file path.")
        _validate_key(key)
        _add_secret_entry(parsed, key, _read_secret_file(key, raw_path))

    if stdin_key is not None:
        _validate_key(stdin_key)
        stdin_value = click.get_text_stream("stdin").read().strip()
        _add_secret_entry(parsed, stdin_key, stdin_value)

    if not parsed:
        raise click.UsageError(
            "Provide at least one secret key (for example: KEY, KEY file:/path, "
            "KEY env:VAR, --from-file KEY=/path, or --stdin KEY)."
        )
    return parsed


def _list_kv_paths_recursive(
    bao_addr: str,
    token: str,
    mount: str,
    prefix: str,
    *,
    depth: int = 0,
) -> list[str]:
    entries = kv_v2_list(bao_addr, token, mount, prefix)
    found: list[str] = []
    for entry in sorted(entries):
        if entry.endswith("/"):
            if depth < _MAX_LIST_DEPTH:
                child_prefix = f"{prefix.rstrip('/')}/{entry.rstrip('/')}"
                for child in _list_kv_paths_recursive(bao_addr, token, mount, child_prefix, depth=depth + 1):
                    found.append(f"{entry}{child}")
            else:
                found.append(entry)
        else:
            found.append(entry)
    return found


@click.group("secret")
@click.option(
    "--openbao-addr",
    default=None,
    help=f"OpenBao server URL (defaults to {BAO_ADDR_ENV} or the selected cluster's auth.openbao_api_addr).",
)
@click.pass_context
def secret(ctx: click.Context, openbao_addr: str | None) -> None:
    """Manage OpenBao task secrets for --secret-ref."""
    ctx.ensure_object(dict)
    ctx.obj["openbao_addr"] = openbao_addr


@secret.command("login")
@click.option(
    "--role",
    default=DEFAULT_OPENBAO_HUMAN_ROLE,
    show_default=True,
    help="OpenBao OIDC role to log in with.",
)
@click.pass_context
def secret_login(ctx: click.Context, role: str) -> None:
    """Authenticate to OpenBao via browser OIDC using the `bao` CLI."""
    bao_addr = _resolve_openbao_addr(ctx)
    bao_bin = shutil.which("bao")
    if bao_bin is None:
        raise click.ClickException("OpenBao CLI 'bao' not found on PATH. Install it with: brew install openbao")

    env = {**os.environ, BAO_ADDR_ENV: bao_addr}
    result = subprocess.run([bao_bin, "login", "-method=oidc", f"-role={role}"], env=env, check=False)
    if result.returncode != 0:
        raise click.ClickException(f"OpenBao login failed (exit code {result.returncode}).")


@secret.command(
    "put",
    help="""Write a KV v2 secret for Iris tasks.

Writes to secret/tasks/users/<email>/<name> (or secret/tasks/teams/<group>/<name>
with --team). By default replaces the secret at <name> with the supplied keys;
pass --merge to keep existing keys and update only the supplied ones.

Examples:

  \b
  # Interactive hidden prompt (recommended)
  iris --cluster=marin secret put hf HF_TOKEN

  \b
  # Read from a file or environment variable
  iris --cluster=marin secret put hf HF_TOKEN file:/path/to/hf-token
  iris --cluster=marin secret put wandb --from-file WANDB_API_KEY=~/.config/wandb-key

  \b
  # Read from stdin
  pbpaste | iris --cluster=marin secret put hf --stdin HF_TOKEN
""",
)
@click.argument("name")
@click.argument("entries", nargs=-1)
@click.option("--team", default=None, help="Write under secret/tasks/teams/<group>/<name> instead of your user vault.")
@click.option("--user", default=None, help="Override the inferred OpenBao user email for secret/tasks/users/<email>.")
@click.option(
    "--from-file",
    "from_files",
    multiple=True,
    metavar="KEY=PATH",
    help="Read a secret value from a file (repeatable).",
)
@click.option(
    "--stdin",
    "stdin_key",
    default=None,
    metavar="KEY",
    help="Read a single secret value from standard input.",
)
@click.option(
    "--merge",
    is_flag=True,
    default=False,
    help="Merge supplied keys into existing keys at this secret path instead of replacing it.",
)
@click.pass_context
def secret_put(
    ctx: click.Context,
    name: str,
    entries: tuple[str, ...],
    team: str | None,
    user: str | None,
    from_files: tuple[str, ...],
    stdin_key: str | None,
    merge: bool,
) -> None:
    """Write a KV v2 secret to OpenBao."""
    bao_addr = _resolve_openbao_addr(ctx)
    token = _resolve_openbao_token(ctx)
    full_ref, job_ref = _resolve_target_ref(ctx, bao_addr, token, name=name, team=team, user=user)
    new_values = _parse_put_entries(entries, from_files, stdin_key)

    mount, subpath = full_ref.split("/", 1)
    payload: dict[str, str] = {}
    if merge:
        try:
            existing = kv_v2_read(bao_addr, token, mount, subpath)
        except OpenBaoError as exc:
            if exc.status_code != 404:
                raise _translate_openbao_error(ctx, exc, target=full_ref) from None
        else:
            for existing_key, existing_value in existing.items():
                if isinstance(existing_key, str) and isinstance(existing_value, str):
                    payload[existing_key] = existing_value
    payload.update(new_values)

    try:
        kv_v2_write(bao_addr, token, mount, subpath, payload)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, target=full_ref) from None

    stored_keys = ", ".join(sorted(payload))
    click.echo(f"Stored {len(payload)} key(s) ({stored_keys}) at {full_ref}.")
    click.echo(f"Use in jobs with: --secret-ref {job_ref}")


@secret.command("list")
@click.option("--team", default=None, help="List secrets under secret/tasks/teams/<group>/.")
@click.option("--user", default=None, help="Override the inferred OpenBao user email.")
@click.option(
    "--keys",
    "show_keys",
    is_flag=True,
    default=False,
    help="Fetch and display key names for each secret (never displays values).",
)
@click.pass_context
def secret_list(
    ctx: click.Context,
    team: str | None,
    user: str | None,
    show_keys: bool,
) -> None:
    """List OpenBao task secret names under your user or team namespace."""
    bao_addr = _resolve_openbao_addr(ctx)
    token = _resolve_openbao_token(ctx)
    full_prefix, display_prefix = _resolve_secret_scope(ctx, bao_addr, token, team=team, user=user)

    mount, subpath_prefix = full_prefix.rstrip("/").split("/", 1)
    try:
        names = _list_kv_paths_recursive(bao_addr, token, mount, subpath_prefix)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, target=full_prefix) from None

    if not names:
        click.echo(f"No secrets found under {full_prefix}")
        return

    rows: list[list[str]] = []
    for rel_name in names:
        secret_ref = f"{display_prefix}{rel_name}"
        if show_keys:
            if rel_name.endswith("/"):
                key_summary = ""
            else:
                try:
                    data = kv_v2_read(bao_addr, token, mount, f"{subpath_prefix}/{rel_name}")
                except OpenBaoError as exc:
                    raise _translate_openbao_error(ctx, exc, target=f"{full_prefix}{rel_name}") from None
                key_summary = ", ".join(sorted(str(k) for k in data))
            rows.append([rel_name, secret_ref, key_summary])
        else:
            rows.append([rel_name, secret_ref])

    headers = ["NAME", "SECRET REF", "KEYS"] if show_keys else ["NAME", "SECRET REF"]
    click.echo(tabulate(rows, headers=headers, tablefmt="plain"))


@secret.command("delete")
@click.argument("name")
@click.option("--team", default=None, help="Delete from secret/tasks/teams/<group>/<name>.")
@click.option("--user", default=None, help="Override the inferred OpenBao user email.")
@click.pass_context
def secret_delete(
    ctx: click.Context,
    name: str,
    team: str | None,
    user: str | None,
) -> None:
    """Delete an OpenBao task secret and all of its versions."""
    bao_addr = _resolve_openbao_addr(ctx)
    token = _resolve_openbao_token(ctx)
    full_ref, _ = _resolve_target_ref(ctx, bao_addr, token, name=name, team=team, user=user)
    mount, subpath = full_ref.split("/", 1)
    try:
        kv_v2_delete_metadata(bao_addr, token, mount, subpath)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, target=full_ref) from None

    click.echo(f"Deleted {full_ref}.")
