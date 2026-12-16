"""Local filesystem backend: files live in a directory on disk.

Keys have the same shape as S3 keys: POSIX paths relative to ``root_dir``,
scoped by the same ``prefix``. So ``mongodb_vfs/docs/a.txt`` is stored at
``<root_dir>/mongodb_vfs/docs/a.txt``, and the paths an agent sees, and the
``source_path`` stored in MongoDB, are identical to an S3 deployment.

Differences from S3 that callers can rely on:

* **ETag** is a stat fingerprint, ``<size>-<mtime_ns>-<inode>`` in hex, not a
  content hash. It is cheap enough for the 10 s poll, and ``list_keys`` and
  ``get_etag`` derive it from the same ``stat`` so the two always agree.
* **Writes are atomic**: content goes to a hidden temp file in the target's
  directory, is fsynced, then ``os.replace``d over the target. Readers never see
  a half-written file, and ``list_keys`` never lists the temp files.
* **Edit conflict detection** is a per-key lock (same process) plus a fingerprint
  re-check just before the replace (other processes). The cross-process check is
  best effort: a write that lands between the re-check and the replace is lost.
* **Containment**: every path is resolved with ``realpath`` and must stay under
  ``root_dir`` *and* inside ``prefix``, so ``..`` segments and symlinks pointing
  outside are rejected with E2009. ``list_keys`` skips symlinks and anything that
  is not a regular file (FIFOs, sockets, devices).
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import stat
import threading
from collections.abc import Iterator
from pathlib import Path

from langchain_mongodb_deepagents_vfs.backends.base import (
    DEFAULT_PREFIX,
    MAX_READ_BYTES,
    ObjectStoreBackend,
    normalize_prefix,
)
from langchain_mongodb_deepagents_vfs.dtypes import (
    FileDownloadResponse,
    FileUploadResponse,
)
from langchain_mongodb_deepagents_vfs.errors import (
    AdapterError,
    ErrorCode,
    file_operation_error,
)

logger = logging.getLogger(__name__)

# Marks this backend's in-flight temp files so list_keys never indexes them.
_TEMP_SUFFIX = ".vfs-tmp"

# Striped locks: bounded memory however many keys are edited, and two different
# keys only contend when they hash to the same stripe.
_LOCK_STRIPES = 64

# O_NONBLOCK stops open() from hanging on a FIFO before we can fstat it and
# refuse it; it has no effect on regular files. O_BINARY matters on Windows.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def _file_error(exc: AdapterError) -> str:
    """Map an AdapterError to a protocol ``FileOperationError`` where possible."""
    return file_operation_error(exc.code) or exc.message


def _fingerprint(st: os.stat_result) -> str:
    """Return the local stand-in for an S3 ETag, derived from one stat result."""
    return f"{st.st_size:x}-{st.st_mtime_ns:x}-{st.st_ino:x}"


class LocalFileSystemBackend(ObjectStoreBackend):
    """ObjectStoreBackend backed by a directory on the local filesystem.

    Args:
        root_dir: Existing directory that plays the role of the bucket.
        prefix: Restrict every key-level operation to keys under this prefix,
            exactly as ``S3Backend`` does. Defaults to ``DEFAULT_PREFIX``;
            pass ``""`` to allow the whole of ``root_dir``.

    Raises:
        AdapterError(E1002): ``root_dir`` does not exist or is not a directory.
    """

    def __init__(
        self, root_dir: str | os.PathLike[str], prefix: str = DEFAULT_PREFIX
    ) -> None:
        root = Path(root_dir).expanduser()
        if not root.is_dir():
            raise AdapterError(
                ErrorCode.E1002_INVALID_BUCKET,
                f"Root directory '{root}' does not exist or is not a directory",
            )
        # Resolve once so every containment check compares real paths.
        self._root = Path(os.path.realpath(root))
        self._prefix = normalize_prefix(prefix)
        self._locks = [threading.Lock() for _ in range(_LOCK_STRIPES)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _key(self, path: str) -> str:
        """Normalize *path* to a key and enforce the prefix, as S3Backend does."""
        if "\x00" in path:
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Path {path!r} contains a NUL byte",
            )
        key = self.normalize_key(path).lstrip("/")
        # S3 treats ".." as literal key text; on disk it walks up a directory,
        # so it is refused outright rather than resolved.
        if ".." in key.split("/"):
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Path '{path}' contains a '..' segment",
            )
        if self._prefix and not key.startswith(self._prefix):
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Path '{path}' is outside the configured prefix '{self._prefix}'",
            )
        return key

    def _path(self, key: str) -> Path:
        """Return the real on-disk path for *key*, refusing anything that escapes.

        ``realpath`` follows symlinks in every existing component, so a link
        inside the prefix that points outside it (or outside ``root_dir``) is
        caught here even though the key text itself looked fine.
        """
        resolved = Path(os.path.realpath(self._root / key))
        try:
            rel = resolved.relative_to(self._root).as_posix()
        except ValueError:
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Key '{key}' resolves outside the root directory",
            ) from None
        if self._prefix and not (rel + "/").startswith(self._prefix):
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Key '{key}' resolves outside the configured prefix '{self._prefix}'",
            )
        return resolved

    def _lock_for(self, key: str) -> threading.Lock:
        return self._locks[hash(key) % _LOCK_STRIPES]

    @staticmethod
    def _open_regular(path: Path, key: str) -> int:
        """Open *path* for reading and return the fd, refusing non-regular files."""
        try:
            fd = os.open(path, _OPEN_FLAGS)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as exc:
            raise AdapterError(
                ErrorCode.E2001_OBJECT_NOT_FOUND, f"Key '{key}' not found"
            ) from exc
        except OSError as exc:
            raise AdapterError(ErrorCode.E2002_OBJECT_READ_FAILED, str(exc)) from exc
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            return fd
        os.close(fd)
        if stat.S_ISDIR(st.st_mode):
            # S3 has no directory objects, so a directory path is "not found".
            raise AdapterError(
                ErrorCode.E2001_OBJECT_NOT_FOUND, f"Key '{key}' not found"
            )
        raise AdapterError(
            ErrorCode.E2002_OBJECT_READ_FAILED, f"Key '{key}' is not a regular file"
        )

    @staticmethod
    def _atomic_write(target: Path, content: bytes) -> None:
        """Write *content* to *target* via temp file + fsync + ``os.replace``."""
        target.parent.mkdir(parents=True, exist_ok=True)
        # Same directory as the target so os.replace stays a same-filesystem
        # rename. The name is truncated to stay under the 255-byte limit.
        tmp = (
            target.parent / f".{target.name[:100]}.{secrets.token_hex(8)}{_TEMP_SUFFIX}"
        )
        # os.open with 0o666 lets the process umask apply, unlike mkstemp's 0600.
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            0o666,
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            # Keep an existing file's permissions across the replace.
            with contextlib.suppress(FileNotFoundError):
                os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
            os.replace(tmp, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    # ------------------------------------------------------------------
    # ObjectStoreBackend implementation
    # ------------------------------------------------------------------

    def read(self, path: str, offset: int = 0, limit: int = -1) -> bytes:
        key = self._key(path)
        fd = self._open_regular(self._path(key), key)
        with os.fdopen(fd, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            start = max(offset, 0)
            available = max(size - start, 0)
            length = available if limit < 0 else min(limit, available)
            # Same ceiling as S3Backend.read(): checked before any body bytes
            # are read, and applied to the ranged length, not the whole file.
            if length > MAX_READ_BYTES:
                raise AdapterError(
                    ErrorCode.E2002_OBJECT_READ_FAILED,
                    f"Object '{key}' is {length} bytes, exceeds the "
                    f"{MAX_READ_BYTES} byte read limit",
                )
            try:
                fh.seek(start)
                # Bounded by length, so a file growing after fstat cannot
                # push the read past the cap.
                return fh.read(length)
            except OSError as exc:
                raise AdapterError(
                    ErrorCode.E2002_OBJECT_READ_FAILED, str(exc)
                ) from exc

    def get_size(self, path: str) -> int:
        key = self._key(path)
        try:
            st = os.stat(self._path(key))
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise AdapterError(
                ErrorCode.E2001_OBJECT_NOT_FOUND, f"Key '{key}' not found"
            ) from exc
        except OSError as exc:
            raise AdapterError(ErrorCode.E2002_OBJECT_READ_FAILED, str(exc)) from exc
        if stat.S_ISDIR(st.st_mode):
            raise AdapterError(
                ErrorCode.E2001_OBJECT_NOT_FOUND, f"Key '{key}' not found"
            )
        if not stat.S_ISREG(st.st_mode):
            raise AdapterError(
                ErrorCode.E2002_OBJECT_READ_FAILED, f"Key '{key}' is not a regular file"
            )
        return st.st_size

    def write(self, path: str, content: bytes) -> None:
        key = self._key(path)
        # Same reasoning as S3Backend.write(): never store what read() refuses.
        if len(content) > MAX_READ_BYTES:
            raise AdapterError(
                ErrorCode.E2003_OBJECT_WRITE_FAILED,
                f"Content is {len(content)} bytes, exceeds the "
                f"{MAX_READ_BYTES} byte limit",
            )
        target = self._path(key)
        with self._lock_for(key):
            try:
                self._atomic_write(target, content)
            except OSError as exc:
                raise AdapterError(
                    ErrorCode.E2003_OBJECT_WRITE_FAILED, str(exc)
                ) from exc

    def edit(self, path: str, old: str, new: str, replace_all: bool = False) -> int:
        key = self._key(path)
        target = self._path(key)
        with self._lock_for(key):
            fd = self._open_regular(target, key)
            with os.fdopen(fd, "rb") as fh:
                before = os.fstat(fh.fileno())
                if before.st_size > MAX_READ_BYTES:
                    raise AdapterError(
                        ErrorCode.E2002_OBJECT_READ_FAILED,
                        f"Object '{key}' is {before.st_size} bytes, exceeds the "
                        f"{MAX_READ_BYTES} byte read limit",
                    )
                body = fh.read(MAX_READ_BYTES + 1)
            if len(body) > MAX_READ_BYTES:
                raise AdapterError(
                    ErrorCode.E2002_OBJECT_READ_FAILED,
                    f"Object '{key}' exceeds the {MAX_READ_BYTES} byte read limit",
                )

            text = body.decode("utf-8")
            occurrences: int = (
                text.count(old) if replace_all else min(text.count(old), 1)
            )
            if occurrences == 0:
                # Nothing to change. Unlike S3, rewriting identical bytes here
                # would bump mtime and make the watcher re-embed the file.
                return 0
            updated = (
                text.replace(old, new) if replace_all else text.replace(old, new, 1)
            ).encode("utf-8")
            if len(updated) > MAX_READ_BYTES:
                raise AdapterError(
                    ErrorCode.E2003_OBJECT_WRITE_FAILED,
                    f"Edited content is {len(updated)} bytes, exceeds the "
                    f"{MAX_READ_BYTES} byte limit",
                )

            # Stand-in for S3's If-Match: another process may have changed the
            # file since we read it. The lock above covers this process.
            try:
                current = os.stat(target)
            except FileNotFoundError as exc:
                raise AdapterError(
                    ErrorCode.E2008_EDIT_CONFLICT, "Concurrent modification detected"
                ) from exc
            if _fingerprint(current) != _fingerprint(before):
                raise AdapterError(
                    ErrorCode.E2008_EDIT_CONFLICT, "Concurrent modification detected"
                )

            try:
                self._atomic_write(target, updated)
            except OSError as exc:
                raise AdapterError(
                    ErrorCode.E2003_OBJECT_WRITE_FAILED, str(exc)
                ) from exc
        return occurrences

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            try:
                self.write(path, content)
                responses.append(FileUploadResponse(path=path))
            except AdapterError as exc:
                logger.warning("Upload failed for path: %s", path)
                responses.append(FileUploadResponse(path=path, error=_file_error(exc)))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            try:
                responses.append(
                    FileDownloadResponse(path=path, content=self.read(path))
                )
            except AdapterError as exc:
                logger.warning("Download failed for path: %s", path)
                responses.append(
                    FileDownloadResponse(path=path, error=_file_error(exc))
                )
        return responses

    def list_keys(self, prefix: str = "") -> Iterator[tuple[str, str]]:
        """Yield ``(key, fingerprint)`` for every regular file under *prefix*.

        All or nothing, like an S3 listing: any directory that cannot be read
        raises E2005 instead of being skipped. A partial listing would make
        PollingWatcher treat the unreadable files as deleted and drop their
        chunks from MongoDB.
        """
        prefix = normalize_prefix(prefix)
        base = self._root / prefix if prefix else self._root
        if not os.path.lexists(base):
            return  # S3 returns an empty listing for a prefix with no objects
        if not Path(os.path.realpath(base)).is_relative_to(self._root):
            raise AdapterError(
                ErrorCode.E2009_PATH_OUTSIDE_PREFIX,
                f"Prefix '{prefix}' resolves outside the root directory",
            )

        def _on_error(exc: OSError) -> None:
            raise AdapterError(ErrorCode.E2005_LIST_FAILED, str(exc)) from exc

        for dirpath, dirnames, filenames in os.walk(
            base, onerror=_on_error, followlinks=False
        ):
            dirnames.sort()  # deterministic, roughly S3's lexicographic order
            for name in sorted(filenames):
                if name.endswith(_TEMP_SUFFIX):
                    continue
                full = os.path.join(dirpath, name)
                try:
                    st = os.lstat(full)
                except FileNotFoundError:
                    continue  # deleted between the directory scan and the stat
                except OSError as exc:
                    raise AdapterError(ErrorCode.E2005_LIST_FAILED, str(exc)) from exc
                # Skip symlinks (escape and duplicate risk) and special files.
                if not stat.S_ISREG(st.st_mode):
                    continue
                key = Path(full).relative_to(self._root).as_posix()
                yield key, _fingerprint(st)

    def get_etag(self, key: str) -> str | None:
        """Return the fingerprint for *key*, or None if missing or outside the prefix.

        Must equal the value ``list_keys`` yields for the same file: the watcher
        compares this against the etag stored in MongoDB to skip re-ingesting.
        """
        try:
            st = os.stat(self._path(self._key(key)))
        except (AdapterError, OSError):
            return None
        return _fingerprint(st) if stat.S_ISREG(st.st_mode) else None
