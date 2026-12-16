"""Unit tests for LocalFileSystemBackend using pytest's tmp_path."""

from __future__ import annotations

import os
import stat
import sys
import threading
from pathlib import Path

import pytest

import langchain_mongodb_deepagents_vfs.backends.local as local_mod
from langchain_mongodb_deepagents_vfs.backends.base import DEFAULT_PREFIX
from langchain_mongodb_deepagents_vfs.backends.local import LocalFileSystemBackend
from langchain_mongodb_deepagents_vfs.errors import AdapterError, ErrorCode

_TEMP_SUFFIX = ".vfs-tmp"


def _put(root: Path, key: str, body: bytes) -> Path:
    """Create *key* under *root* directly on disk, bypassing the backend."""
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return target


def _temp_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.name.endswith(_TEMP_SUFFIX)]


@pytest.fixture
def backend(tmp_path):
    return LocalFileSystemBackend(tmp_path, prefix="")


@pytest.mark.unit
class TestLocalBackendInit:
    def test_invalid_root_dir_raises(self, tmp_path):
        """A root_dir that does not exist is E1002, like a missing bucket."""
        with pytest.raises(AdapterError) as exc_info:
            LocalFileSystemBackend(tmp_path / "nonexistent", prefix="")
        assert exc_info.value.code == ErrorCode.E1002_INVALID_BUCKET

    def test_init_root_is_a_file_raises(self, tmp_path):
        """A root_dir that is a regular file is E1002."""
        f = _put(tmp_path, "file.txt", b"x")
        with pytest.raises(AdapterError) as exc_info:
            LocalFileSystemBackend(f, prefix="")
        assert exc_info.value.code == ErrorCode.E1002_INVALID_BUCKET


@pytest.mark.unit
class TestLocalBackendRead:
    def test_read_existing_object(self, tmp_path, backend):
        """read() returns the whole file body."""
        _put(tmp_path, "file.txt", b"hello world")
        assert backend.read("file.txt") == b"hello world"

    def test_read_missing_object_raises(self, backend):
        """A missing key is E2001."""
        with pytest.raises(AdapterError) as exc_info:
            backend.read("missing.txt")
        assert exc_info.value.code == ErrorCode.E2001_OBJECT_NOT_FOUND

    def test_read_with_offset(self, tmp_path, backend):
        """offset skips leading bytes."""
        _put(tmp_path, "f.txt", b"0123456789")
        assert backend.read("f.txt", offset=5) == b"56789"

    def test_read_offset_past_eof_returns_empty(self, tmp_path, backend):
        """An offset beyond the end yields b"" rather than an error."""
        _put(tmp_path, "f.txt", b"0123456789")
        assert backend.read("f.txt", offset=100) == b""
        assert backend.read("f.txt", offset=100, limit=5) == b""

    def test_read_directory_is_not_found(self, tmp_path, backend):
        """A directory path is E2001, as S3 has no directory objects."""
        (tmp_path / "somedir").mkdir()
        with pytest.raises(AdapterError) as exc_info:
            backend.read("somedir")
        assert exc_info.value.code == ErrorCode.E2001_OBJECT_NOT_FOUND

    @pytest.mark.skipif(sys.platform == "win32", reason="FIFOs are POSIX-only")
    def test_read_fifo_raises_without_hanging(self, tmp_path, backend):
        """A FIFO is refused with E2002 instead of blocking on open()."""
        os.mkfifo(tmp_path / "pipe")
        outcome: dict[str, BaseException | bytes] = {}

        def _target():
            try:
                outcome["result"] = backend.read("pipe")
            except BaseException as exc:  # noqa: BLE001 - recorded for assertion
                outcome["result"] = exc

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=5)
        if t.is_alive():
            # Unblock the stuck reader so the daemon thread can exit.
            fd = os.open(tmp_path / "pipe", os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
            pytest.fail("read() blocked on a FIFO")
        result = outcome["result"]
        assert isinstance(result, AdapterError)
        assert result.code == ErrorCode.E2002_OBJECT_READ_FAILED


@pytest.mark.unit
class TestLocalBackendGetSize:
    def test_get_size_returns_byte_length(self, tmp_path, backend):
        """get_size() reports the file's byte length."""
        _put(tmp_path, "f.txt", b"0123456789")
        assert backend.get_size("f.txt") == 10

    def test_get_size_missing_raises(self, backend):
        """get_size() on a missing key is E2001."""
        with pytest.raises(AdapterError) as ei:
            backend.get_size("missing.txt")
        assert ei.value.code == ErrorCode.E2001_OBJECT_NOT_FOUND


@pytest.mark.unit
class TestReadSizeCap:
    def test_store_read_enforces_cap_itself(self, tmp_path, monkeypatch):
        """The cap lives in LocalFileSystemBackend.read, so every caller is covered."""
        monkeypatch.setattr(local_mod, "MAX_READ_BYTES", 100)
        _put(tmp_path, "big.txt", b"x" * 500)
        _put(tmp_path, "small.txt", b"x" * 50)
        backend = LocalFileSystemBackend(tmp_path, prefix="")

        with pytest.raises(AdapterError) as ei:
            backend.read("big.txt")
        assert ei.value.code == ErrorCode.E2002_OBJECT_READ_FAILED

        assert backend.read("small.txt") == b"x" * 50

    def test_edit_enforces_cap(self, tmp_path, monkeypatch):
        """edit() is a read-modify-write and needs the same ceiling as read()."""
        monkeypatch.setattr(local_mod, "MAX_READ_BYTES", 100)
        _put(tmp_path, "big.txt", b"x" * 500)
        _put(tmp_path, "ok.txt", b"hello world")
        backend = LocalFileSystemBackend(tmp_path, prefix="")

        with pytest.raises(AdapterError) as ei:
            backend.edit("big.txt", "x", "y")
        assert ei.value.code == ErrorCode.E2002_OBJECT_READ_FAILED

        assert backend.edit("ok.txt", "hello", "goodbye") == 1

    def test_edit_result_over_cap_raises(self, tmp_path, monkeypatch):
        """An edit whose result exceeds the cap is E2003 and leaves the file alone."""
        monkeypatch.setattr(local_mod, "MAX_READ_BYTES", 100)
        target = _put(tmp_path, "f.txt", b"a" * 50)
        backend = LocalFileSystemBackend(tmp_path, prefix="")

        with pytest.raises(AdapterError) as ei:
            backend.edit("f.txt", "a", "aaa", replace_all=True)
        assert ei.value.code == ErrorCode.E2003_OBJECT_WRITE_FAILED
        assert target.read_bytes() == b"a" * 50
        assert _temp_files(tmp_path) == []

    def test_write_refuses_oversized_content(self, tmp_path, monkeypatch):
        """Writing past the read cap would store an unreadable file."""
        monkeypatch.setattr(local_mod, "MAX_READ_BYTES", 100)
        backend = LocalFileSystemBackend(tmp_path, prefix="")

        with pytest.raises(AdapterError) as ei:
            backend.write("bomb.txt", b"x" * 500)
        assert ei.value.code == ErrorCode.E2003_OBJECT_WRITE_FAILED
        # nothing was stored
        assert list(tmp_path.iterdir()) == []

        backend.write("ok.txt", b"x" * 10)
        assert backend.read("ok.txt") == b"x" * 10

    def test_download_files_reports_oversized_per_path(self, tmp_path, monkeypatch):
        """download_files funnels through read(), so it inherits the cap."""
        monkeypatch.setattr(local_mod, "MAX_READ_BYTES", 100)
        _put(tmp_path, "big.txt", b"x" * 500)
        _put(tmp_path, "ok.txt", b"x" * 10)
        backend = LocalFileSystemBackend(tmp_path, prefix="")

        responses = backend.download_files(["big.txt", "ok.txt"])
        by_path = {r.path: r for r in responses}
        assert by_path["big.txt"].error is not None
        assert by_path["ok.txt"].error is None
        assert by_path["ok.txt"].content == b"x" * 10


@pytest.mark.unit
class TestPrefixScopeEnforcement:
    """A configured prefix is an isolation boundary on a shared root dir."""

    def test_read_outside_prefix_raises(self, tmp_path):
        """read() of a key outside the prefix is E2009."""
        _put(tmp_path, "other/secret.txt", b"x")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")
        with pytest.raises(AdapterError) as ei:
            backend.read("other/secret.txt")
        assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX

    def test_read_inside_prefix_succeeds(self, tmp_path):
        """read() of a key inside the prefix works."""
        _put(tmp_path, "docs/a.txt", b"hi")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")
        assert backend.read("docs/a.txt") == b"hi"

    def test_write_outside_prefix_raises(self, tmp_path):
        """write() outside the prefix is E2009 and creates nothing."""
        root = tmp_path / "root"
        root.mkdir()
        backend = LocalFileSystemBackend(root, prefix="docs/")
        with pytest.raises(AdapterError) as ei:
            backend.write("../other-tenant/secret.txt", b"payload")
        assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        assert list(root.iterdir()) == []
        assert not (tmp_path / "other-tenant").exists()

    def test_edit_outside_prefix_raises(self, tmp_path):
        """edit() outside the prefix is E2009."""
        target = _put(tmp_path, "other/f.txt", b"foo")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")
        with pytest.raises(AdapterError) as ei:
            backend.edit("other/f.txt", "foo", "bar")
        assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        assert target.read_bytes() == b"foo"

    def test_upload_files_reports_out_of_prefix_per_path(self, tmp_path):
        """upload_files reports permission_denied per out-of-prefix path."""
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")
        responses = backend.upload_files(
            [("docs/ok.txt", b"hi"), ("other/bad.txt", b"nope")]
        )
        by_path = {r.path: r for r in responses}
        assert by_path["docs/ok.txt"].error is None
        assert by_path["other/bad.txt"].error == "permission_denied"
        assert not (tmp_path / "other").exists()

    def test_download_files_reports_out_of_prefix_per_path(self, tmp_path):
        """download_files reports permission_denied per out-of-prefix path."""
        _put(tmp_path, "docs/ok.txt", b"hi")
        _put(tmp_path, "other/bad.txt", b"nope")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")
        responses = backend.download_files(["docs/ok.txt", "other/bad.txt"])
        by_path = {r.path: r for r in responses}
        assert by_path["docs/ok.txt"].content == b"hi"
        assert by_path["other/bad.txt"].error == "permission_denied"

    def test_default_prefix_scopes_to_mongodb_vfs(self, tmp_path):
        """Omitting prefix must not fall back to whole-root access."""
        _put(tmp_path, f"{DEFAULT_PREFIX}f.txt", b"ok")
        _put(tmp_path, "anywhere/f.txt", b"nope")
        backend = LocalFileSystemBackend(tmp_path)

        assert backend.read(f"{DEFAULT_PREFIX}f.txt") == b"ok"
        with pytest.raises(AdapterError) as ei:
            backend.read("anywhere/f.txt")
        assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX

    def test_empty_prefix_opts_into_whole_bucket_access(self, tmp_path):
        """prefix="" is an explicit opt-out, not the default."""
        _put(tmp_path, "anywhere/f.txt", b"ok")
        backend = LocalFileSystemBackend(tmp_path, prefix="")
        assert backend.read("anywhere/f.txt") == b"ok"

    def test_prefix_without_trailing_slash_excludes_sibling_prefix(self, tmp_path):
        """prefix="docs" covers "docs/" keys, not "docs2/"."""
        _put(tmp_path, "docs/a.txt", b"a")
        _put(tmp_path, "docs2/b.txt", b"b")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs")

        assert backend.read("docs/a.txt") == b"a"
        for op in (
            lambda: backend.read("docs2/b.txt"),
            lambda: backend.write("docs2/c.txt", b"c"),
            lambda: backend.edit("docs2/b.txt", "b", "x"),
            lambda: backend.get_size("docs2/b.txt"),
        ):
            with pytest.raises(AdapterError) as ei:
                op()
            assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        files = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.txt")}
        assert files == {"docs/a.txt", "docs2/b.txt"}
        assert (tmp_path / "docs2/b.txt").read_bytes() == b"b"

    def test_get_etag_respects_prefix(self, tmp_path):
        """get_etag() returns None for keys outside the prefix."""
        _put(tmp_path, "docs/a.txt", b"a")
        _put(tmp_path, "docs2/b.txt", b"b")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs")
        assert backend.get_etag("docs/a.txt")
        assert backend.get_etag("docs2/b.txt") is None


@pytest.mark.unit
class TestPathContainment:
    def test_dotdot_segment_raises(self, tmp_path):
        """A '..' segment is E2009 even when it would resolve inside the prefix."""
        _put(tmp_path, "docs/a.txt", b"a")
        backend = LocalFileSystemBackend(tmp_path, prefix="")
        for path in ("docs/../docs/a.txt", "../outside.txt", "docs/.."):
            with pytest.raises(AdapterError) as ei:
                backend.read(path)
            assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX

    def test_nul_byte_path_raises(self, backend):
        """A NUL byte in the path is E2009 for every operation."""
        for op in (
            lambda: backend.read("a\x00b.txt"),
            lambda: backend.write("a\x00b.txt", b"x"),
            lambda: backend.edit("a\x00b.txt", "a", "b"),
            lambda: backend.get_size("a\x00b.txt"),
        ):
            with pytest.raises(AdapterError) as ei:
                op()
            assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        assert backend.get_etag("a\x00b.txt") is None

    def test_symlink_outside_root_rejected(self, tmp_path):
        """A symlink inside root that points outside root is E2009."""
        root = tmp_path / "root"
        root.mkdir()
        outside = _put(tmp_path, "outside/secret.txt", b"secret")
        (root / "link.txt").symlink_to(outside)
        backend = LocalFileSystemBackend(root, prefix="")

        for op in (
            lambda: backend.read("link.txt"),
            lambda: backend.write("link.txt", b"x"),
            lambda: backend.edit("link.txt", "secret", "x"),
            lambda: backend.get_size("link.txt"),
        ):
            with pytest.raises(AdapterError) as ei:
                op()
            assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        assert backend.get_etag("link.txt") is None
        assert outside.read_bytes() == b"secret"

    def test_symlink_outside_prefix_rejected(self, tmp_path):
        """A symlink inside the prefix that points elsewhere in root is E2009."""
        secret = _put(tmp_path, "other/secret.txt", b"secret")
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "link.txt").symlink_to(secret)
        (tmp_path / "docs" / "linkdir").symlink_to(tmp_path / "other")
        backend = LocalFileSystemBackend(tmp_path, prefix="docs/")

        for path in ("docs/link.txt", "docs/linkdir/secret.txt"):
            with pytest.raises(AdapterError) as ei:
                backend.read(path)
            assert ei.value.code == ErrorCode.E2009_PATH_OUTSIDE_PREFIX
        assert secret.read_bytes() == b"secret"


@pytest.mark.unit
class TestLocalBackendWrite:
    def test_write_creates_object(self, tmp_path, backend):
        """write() creates the file on disk."""
        backend.write("new.txt", b"content")
        assert (tmp_path / "new.txt").read_bytes() == b"content"

    def test_write_overwrites_existing(self, tmp_path, backend):
        """write() replaces existing content."""
        _put(tmp_path, "f.txt", b"old")
        backend.write("f.txt", b"new")
        assert (tmp_path / "f.txt").read_bytes() == b"new"

    def test_write_creates_parent_dirs(self, tmp_path, backend):
        """write() creates missing parent directories."""
        backend.write("a/b/c/deep.txt", b"deep")
        assert (tmp_path / "a/b/c/deep.txt").read_bytes() == b"deep"

    def test_write_is_atomic_no_temp_left(self, tmp_path, backend, monkeypatch):
        """Writes leave no temp files, even when the final replace fails."""
        backend.write("docs/a.txt", b"one")
        backend.write("docs/a.txt", b"two")
        assert _temp_files(tmp_path) == []

        def _boom(src, dst):
            raise OSError("replace failed")

        monkeypatch.setattr(local_mod.os, "replace", _boom)
        with pytest.raises(AdapterError) as ei:
            backend.write("docs/a.txt", b"three")
        assert ei.value.code == ErrorCode.E2003_OBJECT_WRITE_FAILED
        assert (tmp_path / "docs/a.txt").read_bytes() == b"two"
        assert _temp_files(tmp_path) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
    def test_write_respects_umask(self, tmp_path, backend):
        """A new file gets 0o666 & ~umask, not mkstemp's 0o600."""
        old = os.umask(0o027)
        try:
            backend.write("new.txt", b"x")
        finally:
            os.umask(old)
        assert stat.S_IMODE((tmp_path / "new.txt").stat().st_mode) == 0o640

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
    def test_write_preserves_existing_mode(self, tmp_path, backend):
        """Overwriting keeps the existing file's permission bits."""
        target = _put(tmp_path, "f.txt", b"old")
        target.chmod(0o600)
        backend.write("f.txt", b"new")
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert target.read_bytes() == b"new"

    def test_write_onto_directory_raises(self, tmp_path, backend):
        """Writing over an existing directory is E2003 and leaves no temp file."""
        (tmp_path / "d").mkdir()
        with pytest.raises(AdapterError) as ei:
            backend.write("d", b"x")
        assert ei.value.code == ErrorCode.E2003_OBJECT_WRITE_FAILED
        assert (tmp_path / "d").is_dir()
        assert _temp_files(tmp_path) == []


@pytest.mark.unit
class TestLocalBackendEdit:
    def test_edit_replaces_first_occurrence(self, tmp_path, backend):
        """edit() replaces only the first match by default."""
        _put(tmp_path, "f.txt", b"foo foo foo")
        assert backend.edit("f.txt", "foo", "bar") == 1
        assert (tmp_path / "f.txt").read_bytes() == b"bar foo foo"

    def test_edit_replace_all(self, tmp_path, backend):
        """replace_all=True replaces every match and returns the count."""
        _put(tmp_path, "f.txt", b"foo foo foo")
        assert backend.edit("f.txt", "foo", "bar", replace_all=True) == 3
        assert (tmp_path / "f.txt").read_bytes() == b"bar bar bar"

    def test_edit_missing_file_raises(self, backend):
        """edit() on a missing key is E2001."""
        with pytest.raises(AdapterError) as exc_info:
            backend.edit("missing.txt", "a", "b")
        assert exc_info.value.code == ErrorCode.E2001_OBJECT_NOT_FOUND

    def test_edit_no_match_does_not_write(self, tmp_path, backend):
        """An edit with no match returns 0 and leaves mtime and inode alone."""
        target = _put(tmp_path, "f.txt", b"hello")
        os.utime(target, ns=(1_000_000_000, 1_000_000_000))
        before = target.stat()
        assert backend.edit("f.txt", "absent", "x") == 0
        after = target.stat()
        assert after.st_mtime_ns == before.st_mtime_ns
        assert after.st_ino == before.st_ino
        assert target.read_bytes() == b"hello"

    def test_edit_detects_external_change(self, tmp_path, backend, monkeypatch):
        """A change between the read and the re-check raises E2008, not a lost write."""
        target = _put(tmp_path, "f.txt", b"foo bar")
        real_stat = os.stat
        fired = []

        def _racing_stat(path, *args, **kwargs):
            if not fired and Path(path) == Path(os.path.realpath(target)):
                fired.append(True)
                # Another process rewrites the file after edit() read it.
                target.write_bytes(b"external change, longer")
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(local_mod.os, "stat", _racing_stat)
        with pytest.raises(AdapterError) as ei:
            backend.edit("f.txt", "foo", "baz")
        assert fired, "re-check stat was never called"
        assert ei.value.code == ErrorCode.E2008_EDIT_CONFLICT
        assert target.read_bytes() == b"external change, longer"
        assert _temp_files(tmp_path) == []

    def test_edit_concurrent_threads_no_lost_updates(self, tmp_path, backend):
        """4 threads x 50 edits on one key all land; none are lost or conflict."""
        target = _put(tmp_path, "f.txt", b"x")
        errors: list[BaseException] = []
        results: list[int] = []
        lock = threading.Lock()

        def _worker():
            for _ in range(50):
                try:
                    n = backend.edit("f.txt", "x", "xx")
                except BaseException as exc:  # noqa: BLE001 - recorded for assertion
                    with lock:
                        errors.append(exc)
                else:
                    with lock:
                        results.append(n)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not any(t.is_alive() for t in threads)
        assert errors == []
        assert results == [1] * 200
        assert target.read_bytes() == b"x" * 201


@pytest.mark.unit
class TestLocalBackendEtag:
    def test_etag_matches_get_etag(self, tmp_path, backend):
        """list_keys and get_etag agree on every key."""
        _put(tmp_path, "a.txt", b"a")
        _put(tmp_path, "sub/b.txt", b"bb")
        listed = dict(backend.list_keys())
        assert set(listed) == {"a.txt", "sub/b.txt"}
        for key, etag in listed.items():
            assert backend.get_etag(key) == etag

    def test_etag_changes_on_write(self, tmp_path, backend):
        """A write, even of the same size, changes the ETag."""
        _put(tmp_path, "f.txt", b"aaaa")
        before = backend.get_etag("f.txt")
        backend.write("f.txt", b"bbbb")
        after = backend.get_etag("f.txt")
        assert before and after and before != after

    def test_etag_stable_without_change(self, tmp_path, backend):
        """Repeated lookups and reads do not change the ETag."""
        _put(tmp_path, "f.txt", b"hello")
        first = backend.get_etag("f.txt")
        backend.read("f.txt")
        assert backend.get_etag("f.txt") == first
        assert dict(backend.list_keys())["f.txt"] == first

    def test_get_etag_missing_returns_none(self, tmp_path, backend):
        """get_etag() is None for a missing key or a directory."""
        (tmp_path / "d").mkdir()
        assert backend.get_etag("missing.txt") is None
        assert backend.get_etag("d") is None


@pytest.mark.unit
class TestLocalBackendListKeys:
    def test_list_keys_returns_all(self, tmp_path, backend):
        """list_keys() yields every file."""
        _put(tmp_path, "a.txt", b"a")
        _put(tmp_path, "b.txt", b"b")
        keys = list(backend.list_keys())
        assert {k for k, _ in keys} == {"a.txt", "b.txt"}

    def test_list_keys_with_prefix(self, tmp_path, backend):
        """list_keys(prefix) only yields keys under that prefix."""
        _put(tmp_path, "docs/a.txt", b"a")
        _put(tmp_path, "images/b.png", b"b")
        keys = list(backend.list_keys(prefix="docs/"))
        assert all(k.startswith("docs/") for k, _ in keys)
        assert len(keys) == 1

    def test_list_keys_normalizes_prefix(self, tmp_path, backend):
        """ "docs" and "/docs" list "docs/" keys, not "docs2/"."""
        _put(tmp_path, "docs/a.txt", b"a")
        _put(tmp_path, "docs2/b.txt", b"b")
        for prefix in ("docs", "/docs"):
            keys = [k for k, _ in backend.list_keys(prefix=prefix)]
            assert keys == ["docs/a.txt"]

    def test_list_keys_includes_etag(self, tmp_path, backend):
        """Each listed key carries a non-empty ETag."""
        _put(tmp_path, "f.txt", b"hello")
        keys = list(backend.list_keys())
        assert len(keys) == 1
        key, etag = keys[0]
        assert etag != ""

    def test_list_keys_missing_prefix_is_empty(self, backend):
        """A prefix with no directory lists nothing, like S3."""
        assert list(backend.list_keys(prefix="nope/")) == []

    def test_list_keys_skips_symlinks(self, tmp_path):
        """Symlinks to files and directories are not listed."""
        root = tmp_path / "root"
        root.mkdir()
        _put(root, "docs/real.txt", b"r")
        outside = _put(tmp_path, "outside/secret.txt", b"s")
        (root / "docs" / "link.txt").symlink_to(root / "docs" / "real.txt")
        (root / "docs" / "escape.txt").symlink_to(outside)
        (root / "docs" / "linkdir").symlink_to(tmp_path / "outside")
        backend = LocalFileSystemBackend(root, prefix="")
        assert [k for k, _ in backend.list_keys()] == ["docs/real.txt"]

    @pytest.mark.skipif(sys.platform == "win32", reason="FIFOs are POSIX-only")
    def test_list_keys_skips_special_files(self, tmp_path, backend):
        """FIFOs are not listed."""
        _put(tmp_path, "docs/a.txt", b"a")
        os.mkfifo(tmp_path / "docs" / "pipe")
        assert [k for k, _ in backend.list_keys()] == ["docs/a.txt"]

    def test_list_keys_skips_temp_files(self, tmp_path, backend):
        """In-flight *.vfs-tmp files are never listed."""
        _put(tmp_path, "docs/a.txt", b"a")
        _put(tmp_path, f"docs/.a.txt.0123456789abcdef{_TEMP_SUFFIX}", b"partial")
        assert [k for k, _ in backend.list_keys()] == ["docs/a.txt"]

    @pytest.mark.skipif(
        sys.platform == "win32" or getattr(os, "geteuid", lambda: -1)() == 0,
        reason="needs POSIX permissions and a non-root user",
    )
    def test_list_keys_unreadable_dir_raises(self, tmp_path, backend):
        """An unreadable directory fails the whole listing with E2005."""
        _put(tmp_path, "docs/a.txt", b"a")
        locked = tmp_path / "docs" / "locked"
        _put(tmp_path, "docs/locked/b.txt", b"b")
        locked.chmod(0o000)
        try:
            with pytest.raises(AdapterError) as ei:
                list(backend.list_keys())
            assert ei.value.code == ErrorCode.E2005_LIST_FAILED
        finally:
            locked.chmod(0o755)


@pytest.mark.unit
class TestLocalBackendUploadDownload:
    def test_upload_multiple_files(self, tmp_path, backend):
        """upload_files writes each file and reports no errors."""
        files = [("a.txt", b"aaa"), ("b.txt", b"bbb")]
        responses = backend.upload_files(files)
        assert [r.path for r in responses] == ["a.txt", "b.txt"]
        assert all(r.error is None for r in responses)
        assert (tmp_path / "a.txt").read_bytes() == b"aaa"
        assert (tmp_path / "b.txt").read_bytes() == b"bbb"

    def test_download_multiple_files(self, tmp_path, backend):
        """download_files returns each file's content."""
        _put(tmp_path, "a.txt", b"aaa")
        _put(tmp_path, "b.txt", b"bbb")
        results = backend.download_files(["a.txt", "b.txt"])
        data_map = {r.path: r.content for r in results}
        assert data_map["a.txt"] == b"aaa"
        assert data_map["b.txt"] == b"bbb"

    def test_download_partial_failure_keeps_successes(self, tmp_path, backend):
        """Protocol contract: one response per input, failures don't sink the batch."""
        _put(tmp_path, "a.txt", b"aaa")
        results = backend.download_files(["a.txt", "missing.txt"])
        assert [r.path for r in results] == ["a.txt", "missing.txt"]
        assert results[0].error is None
        assert results[0].content == b"aaa"
        assert results[1].error == "file_not_found"
        assert results[1].content is None


@pytest.mark.unit
class TestLocalBackendKeyNormalization:
    def test_normalize_windows_path(self, tmp_path, backend):
        """Backslash paths normalize to forward-slash keys and resolve on disk."""
        result = LocalFileSystemBackend.normalize_key("docs\\subdir\\file.txt")
        assert "\\" not in result
        assert "/" in result
        _put(tmp_path, "docs/subdir/file.txt", b"win")
        assert backend.read("docs\\subdir\\file.txt") == b"win"
