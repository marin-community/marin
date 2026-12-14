# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Guarded fsspec construction and open entry points.

``url_to_fs``, ``open_url``, and ``filesystem`` are drop-in replacements for
``fsspec.core.url_to_fs``, ``fsspec.open``, and ``fsspec.filesystem`` that
automatically wrap GCS filesystems in a :class:`CrossRegionGuardedFS` and inject
finite botocore timeouts into S3/R2 filesystems (#6487). Importing this module
also gives GCS and S3 directory listings a zero-second expiry unless fsspec was
explicitly configured otherwise.
"""

import logging
from typing import Any, cast

import fsspec
from fsspec.implementations.local import LocalFileSystem

from rigging.filesystem.cross_region import (
    CrossRegionGuardedFS,
    _fs_is_gcs,
    _is_gcs_protocol,
    _is_gcs_url,
)
from rigging.filesystem.listing_cache import configure_listing_cache_defaults
from rigging.filesystem.s3_compat import s3_credential_options, s3_python_config_kwargs
from rigging.filesystem.s3_refresh import S3RefreshHooks

logger = logging.getLogger(__name__)

# Register by class path so importing the factory does not load the mirror's
# distributed-lock backends. fsspec imports the class on the first mirror:// use.
fsspec.register_implementation("mirror", "rigging.filesystem.mirror.MirrorFileSystem")

# fsspec has no constructor-default hook shared by raw and guarded entry points.
# Its environment/file config is loaded before this point, so explicit cache settings win.
configure_listing_cache_defaults()


def _s3_filesystem_options(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Merge explicit S3 options with configured credentials and request bounds.

    Caller-supplied ``config_kwargs`` values win; we only fill in keys the
    caller did not set. See #6487.

    We seed ``config_kwargs`` from the ``FSSPEC_S3`` config block first. fsspec
    builds the filesystem by shallow-merging ``{**conf, **kwargs}``, so a bare
    ``config_kwargs`` here would *replace* (not merge with) any ``config_kwargs``
    in ``FSSPEC_S3`` -- silently dropping settings like
    ``{"s3": {"addressing_style": "virtual"}}`` that S3-compatible endpoints
    (CoreWeave object storage) require, which then hangs/path-style-rejects.
    """
    conf = fsspec.config.conf.get("s3") or {}
    config_kwargs = {**(conf.get("config_kwargs") or {}), **dict(kwargs.get("config_kwargs") or {})}
    for key, value in s3_python_config_kwargs().items():
        config_kwargs.setdefault(key, value)
    result = {**kwargs, "config_kwargs": config_kwargs}
    if kwargs.get("anon") or any(name in kwargs for name in ("key", "secret", "token", "session")):
        return result
    if "profile" not in kwargs:
        result.update(s3_credential_options())
    if "key" not in result and "event_hooks" not in result:
        # fsspec merges the FSSPEC_S3 block into these options when it builds the session.
        result["event_hooks"] = S3RefreshHooks(result.get("profile", conf.get("profile")))
    return result


def url_to_fs(url: str, **kwargs: Any) -> tuple[Any, str]:
    """Like ``fsspec.core.url_to_fs`` but wraps GCS filesystems in a cross-region guard.

    Returns ``(fs, path)``.  For non-GCS URLs the filesystem is returned
    unwrapped.  ``mirror://`` URLs are handled by :class:`MirrorFileSystem`.
    GCS/S3 listings expire immediately by default, and S3/R2 URLs get finite
    timeouts injected (#6487).
    """
    fs, path = unbudgeted_url_to_fs(url, **kwargs)
    if _fs_is_gcs(fs):
        fs = CrossRegionGuardedFS(fs)
    return fs, path


def unbudgeted_url_to_fs(url: str, **kwargs: Any) -> tuple[Any, str]:
    """Like :func:`url_to_fs` without the GCS cross-region guard.

    For a long-lived service reading state it wrote. The guard's budget is
    cumulative and never resets, so these reads would eventually exhaust it.
    ``mirror://`` URLs still charge their copies to the budget.
    """
    if url.startswith("s3://"):
        kwargs = _s3_filesystem_options(kwargs)
    return fsspec.core.url_to_fs(url, **kwargs)


def is_remote_path(path: str) -> bool:
    """True if ``path`` resolves to a remote filesystem (e.g. ``gs://``, ``s3://``) rather than the
    local disk. A bare path or ``file://`` URL is local; anything with a remote scheme is not."""
    fs, _ = url_to_fs(path)
    return not isinstance(fs, LocalFileSystem)


def open_url(url: str, mode: str = "rb", **kwargs: Any) -> fsspec.core.OpenFile:
    """Like ``fsspec.open`` but checks the cross-region budget for GCS reads.

    For read modes on GCS URLs, eagerly stats the file and charges the
    transfer budget.  Then delegates to ``fsspec.open`` for the actual I/O.
    """
    if "r" in mode and _is_gcs_url(url):
        fs, path = fsspec.core.url_to_fs(url)
        guarded = CrossRegionGuardedFS(fs)
        guarded._guard_read(path)
    if url.startswith("s3://"):
        kwargs = _s3_filesystem_options(kwargs)
    return cast(fsspec.core.OpenFile, fsspec.open(url, mode, **kwargs))


def filesystem(protocol: str, **kwargs: Any) -> Any:
    """Like ``fsspec.filesystem`` but wraps GCS filesystems in a cross-region guard.

    GCS/S3 listings expire immediately by default, and S3/R2 filesystems get
    finite timeouts injected (#6487)."""
    if protocol in ("s3", "s3a"):
        kwargs = _s3_filesystem_options(kwargs)
    fs = fsspec.filesystem(protocol, **kwargs)
    if _is_gcs_protocol(protocol):
        fs = CrossRegionGuardedFS(fs)
    return fs
