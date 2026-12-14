# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Thin Click CLI for managing personal OpenBao task secrets (`iris secret`).

Delegates OpenBao address/token resolution, identity inference, and KV v2
operations to :class:`rigging.openbao.OpenBaoClient`. Shared team secrets under
``secret/tasks/teams/<group>/*`` are managed by operators via ``bao``.
"""

import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import click
from rigging.openbao import (
    BAO_ADDR_ENV,
    BAO_TOKEN_ENV,
    OpenBaoClient,
    OpenBaoError,
    OpenBaoTokenMissingError,
    resolve_openbao_addr,
)
from rigging.openbao_secrets import (
    TASK_USER_ME_PREFIX,
    TASK_USERS_REF_PREFIX,
    validate_openbao_user_segment,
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

from iris.cluster.secrets import format_cluster_flag

DEFAULT_OPENBAO_HUMAN_ROLE = "human-s3"

_SECRET_PUT_KEY_RE = re.compile(r"[A-Z_][A-Z0-9_]*\Z")
_CMDLINE_SECRET_WARNING = (
    "Warning: passing secret values on the command line can expose them in shell history. "
    "Prefer interactive prompts, --from-file, --stdin, or KEY file:/path."
)


def _login_command_hint(ctx: click.Context) -> str:
    obj = ctx.obj or {}
    return f"iris {format_cluster_flag(obj.get('cluster_name'))} secret login"


def _openbao_addr(ctx: click.Context) -> str:
    obj = ctx.obj or {}
    explicit = obj.get("openbao_addr")
    config = obj.get("config")
    config_addr = config.auth.openbao_api_addr if config is not None and config.auth is not None else None
    if not (explicit or config_addr or os.environ.get(BAO_ADDR_ENV, "").strip()):
        if config is not None:
            cluster_name = obj.get("cluster_name") or config.name or "selected"
            raise click.ClickException(
                f"Cluster {cluster_name!r} does not configure auth.openbao_api_addr. "
                f"Pass --openbao-addr or set {BAO_ADDR_ENV}."
            )
        raise click.ClickException(
            "No OpenBao address configured. Pass --cluster=<cluster> "
            f"(for example, --cluster=marin), --openbao-addr, or set {BAO_ADDR_ENV}."
        )
    try:
        return resolve_openbao_addr(explicit=explicit, config_addr=config_addr)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None


def _openbao_client(ctx: click.Context) -> OpenBaoClient:
    addr = _openbao_addr(ctx)
    try:
        return OpenBaoClient.from_local_token(addr)
    except OpenBaoTokenMissingError as exc:
        raise click.ClickException(f"{exc}. Run `{_login_command_hint(ctx)}`.") from None
    except OpenBaoError as exc:
        raise click.ClickException(str(exc)) from None


def _translate_openbao_error(
    ctx: click.Context,
    exc: OpenBaoError,
    *,
    client: OpenBaoClient,
    target: str,
) -> click.ClickException:
    if exc.status_code == 403:
        try:
            valid = client.is_token_valid()
        except OpenBaoError:
            valid = True
        if not valid:
            return click.ClickException(f"OpenBao token is invalid or expired. Run `{_login_command_hint(ctx)}`.")
        return click.ClickException(f"OpenBao policy denied access to {target}.")
    return click.ClickException(str(exc))


def _resolve_secret_scope(
    ctx: click.Context,
    client: OpenBaoClient,
    *,
    user: str | None,
) -> tuple[str, str]:
    """Return ``(full_prefix, display_prefix)`` for personal OpenBao task secrets."""
    if user is not None:
        try:
            owner = validate_openbao_user_segment(user)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
        if owner == "me":
            raise click.UsageError("--user must be a concrete user identity, not 'me'.")
        prefix = f"{TASK_USERS_REF_PREFIX}{owner}/"
        return prefix, prefix

    try:
        inferred = client.infer_user()
    except OpenBaoError as exc:
        if exc.status_code == 403:
            raise click.ClickException(
                f"OpenBao token is invalid or expired. Run `{_login_command_hint(ctx)}`."
            ) from None
        raise click.ClickException(str(exc)) from None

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
    return f"{TASK_USERS_REF_PREFIX}{owner}/", TASK_USER_ME_PREFIX


def _resolve_target_ref(
    ctx: click.Context,
    client: OpenBaoClient,
    *,
    name: str,
    user: str | None,
) -> tuple[str, str]:
    full_prefix, display_prefix = _resolve_secret_scope(ctx, client, user=user)
    try:
        full_ref = validate_secret_ref(f"{full_prefix}{name}")
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    return full_ref, f"{display_prefix}{name}"


def _validate_key(key: str) -> str:
    if not _SECRET_PUT_KEY_RE.fullmatch(key):
        raise click.UsageError(
            "Invalid secret key name: expected uppercase letters, digits, and underscores (for example, HF_TOKEN)."
        )
    try:
        validate_secret_name(key)
    except ValueError as exc:
        raise click.UsageError(f"Invalid secret key name: {exc}") from None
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
        return path.read_text(encoding="utf-8").rstrip("\n")
    except FileNotFoundError:
        raise click.ClickException(f"Secret file for {key!r} does not exist: {path}") from None
    except (OSError, UnicodeError):
        raise click.ClickException(f"Could not read secret file for {key!r}: {path}") from None


def _resolve_source_reference(key: str, source: str) -> str:
    if source.startswith(FILE_SCHEME):
        raw_path = source.removeprefix(FILE_SCHEME)
        if not raw_path:
            raise click.ClickException(f"Secret file reference for {key!r} has an empty path.")
        return _read_secret_file(key, raw_path)
    try:
        return resolve_secret_spec(source).value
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
            _add_secret_entry(parsed, key, _resolve_source_reference(key, raw_entries[idx + 1]))
            idx += 2
        else:
            if is_secret_reference(item):
                raise click.UsageError(f"Unexpected secret source {item!r} without a preceding KEY name.")
            key = _validate_key(item)
            _add_secret_entry(parsed, key, click.prompt(f"Value for {key}", hide_input=True).rstrip("\n"))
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
        _add_secret_entry(parsed, stdin_key, click.get_text_stream("stdin").read().rstrip("\n"))

    if not parsed:
        raise click.UsageError(
            "Provide at least one secret key (for example: KEY, KEY file:/path, "
            "KEY env:VAR, --from-file KEY=/path, or --stdin KEY)."
        )
    return parsed


@click.group("secret")
@click.option(
    "--openbao-addr",
    default=None,
    help=f"OpenBao server URL (defaults to the selected cluster's auth.openbao_api_addr, then {BAO_ADDR_ENV}).",
)
@click.pass_context
def secret(ctx: click.Context, openbao_addr: str | None) -> None:
    """Manage personal OpenBao task secrets for --secret-ref."""
    ctx.ensure_object(dict)
    ctx.obj["openbao_addr"] = openbao_addr


@secret.command("login")
@click.option("--role", default=DEFAULT_OPENBAO_HUMAN_ROLE, show_default=True, help="OpenBao OIDC role to log in with.")
@click.pass_context
def secret_login(ctx: click.Context, role: str) -> None:
    """Authenticate to OpenBao via browser OIDC using the `bao` CLI."""
    bao_addr = _openbao_addr(ctx)
    bao_bin = shutil.which("bao")
    if bao_bin is None:
        raise click.ClickException("OpenBao CLI 'bao' not found on PATH. Install it with: brew install openbao")

    if os.environ.get(BAO_TOKEN_ENV, "").strip():
        click.echo(
            f"Warning: {BAO_TOKEN_ENV} is set in your environment and takes precedence over ~/.vault-token. "
            f"Run `unset {BAO_TOKEN_ENV}` so subsequent `iris secret` commands use the new login.",
            err=True,
        )

    env = {**os.environ, BAO_ADDR_ENV: bao_addr}
    result = subprocess.run([bao_bin, "login", "-no-print", "-method=oidc", f"-role={role}"], env=env, check=False)
    if result.returncode != 0:
        raise click.ClickException(f"OpenBao login failed (exit code {result.returncode}).")


@secret.command(
    "put",
    help="""Write a personal KV v2 secret for Iris tasks.

Writes to secret/tasks/users/<email>/<name>. By default replaces the secret at
<name> with the supplied keys; pass --merge to keep existing keys and update
only the supplied ones.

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
@click.option("--user", default=None, help="Override the inferred OpenBao user email for secret/tasks/users/<email>.")
@click.option("--from-file", "from_files", multiple=True, metavar="KEY=PATH", help="Read a secret value from a file.")
@click.option("--stdin", "stdin_key", default=None, metavar="KEY", help="Read a single secret value from stdin.")
@click.option("--merge", is_flag=True, default=False, help="Merge supplied keys into existing keys at this path.")
@click.pass_context
def secret_put(
    ctx: click.Context,
    name: str,
    entries: tuple[str, ...],
    user: str | None,
    from_files: tuple[str, ...],
    stdin_key: str | None,
    merge: bool,
) -> None:
    """Write a personal KV v2 secret to OpenBao."""
    client = _openbao_client(ctx)
    full_ref, job_ref = _resolve_target_ref(ctx, client, name=name, user=user)
    new_values = _parse_put_entries(entries, from_files, stdin_key)

    payload: dict[str, str] = {}
    if merge:
        try:
            existing = client.kv_read(full_ref)
        except OpenBaoError as exc:
            if exc.status_code != 404:
                raise _translate_openbao_error(ctx, exc, client=client, target=full_ref) from None
        else:
            for existing_key, existing_value in existing.items():
                if not isinstance(existing_key, str) or not isinstance(existing_value, str):
                    raise click.ClickException(
                        f"Existing secret at {full_ref} contains a non-string key or value for {existing_key!r}; "
                        "cannot safely --merge."
                    )
                payload[existing_key] = existing_value
    payload.update(new_values)

    try:
        client.kv_write(full_ref, payload)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, client=client, target=full_ref) from None

    stored_keys = ", ".join(sorted(payload))
    click.echo(f"Stored {len(payload)} key(s) ({stored_keys}) at {full_ref}.")
    click.echo(f"Use in jobs with: --secret-ref {job_ref}")


@secret.command("list")
@click.option("--user", default=None, help="Override the inferred OpenBao user email.")
@click.option("--keys", "show_keys", is_flag=True, default=False, help="Display key names for each secret (no values).")
@click.pass_context
def secret_list(ctx: click.Context, user: str | None, show_keys: bool) -> None:
    """List personal OpenBao task secret names under your user namespace."""
    client = _openbao_client(ctx)
    full_prefix, display_prefix = _resolve_secret_scope(ctx, client, user=user)

    try:
        names = client.kv_list(full_prefix, recursive=True)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, client=client, target=full_prefix) from None

    if not names:
        click.echo(f"No secrets found under {full_prefix}")
        return

    rows: list[list[str]] = []
    for rel_name in names:
        secret_ref = f"{display_prefix}{rel_name}"
        if show_keys:
            target_ref = f"{full_prefix}{rel_name}"
            try:
                data = client.kv_read(target_ref)
            except OpenBaoError as exc:
                raise _translate_openbao_error(ctx, exc, client=client, target=target_ref) from None
            rows.append([rel_name, secret_ref, ", ".join(sorted(str(k) for k in data))])
        else:
            rows.append([rel_name, secret_ref])

    headers = ["NAME", "SECRET REF", "KEYS"] if show_keys else ["NAME", "SECRET REF"]
    click.echo(tabulate(rows, headers=headers, tablefmt="plain"))


@secret.command("delete")
@click.argument("name")
@click.option("--user", default=None, help="Override the inferred OpenBao user email.")
@click.option("-y", "--yes", is_flag=True, default=False, help="Skip the deletion confirmation prompt.")
@click.pass_context
def secret_delete(ctx: click.Context, name: str, user: str | None, yes: bool) -> None:
    """Delete a personal OpenBao task secret and all of its versions."""
    client = _openbao_client(ctx)
    full_ref, _ = _resolve_target_ref(ctx, client, name=name, user=user)
    if not yes and not click.confirm(f"Permanently delete {full_ref} and all of its versions?"):
        click.echo("Aborted.")
        return

    try:
        client.kv_delete(full_ref)
    except OpenBaoError as exc:
        raise _translate_openbao_error(ctx, exc, client=client, target=full_ref) from None

    click.echo(f"Deleted {full_ref}.")
