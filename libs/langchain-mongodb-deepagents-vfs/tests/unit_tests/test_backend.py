"""Unit tests for MongoFilesystemBackend initialization reporting."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import boto3
import mongomock
import pytest

from langchain_mongodb_deepagents_vfs.backend import MongoFilesystemBackend
from langchain_mongodb_deepagents_vfs.dtypes import SyncReport
from langchain_mongodb_deepagents_vfs.watcher.polling import PollingWatcher


def _backend_with_stubs(
    watcher_start_error: Exception | None = None,
    index_provision_error: Exception | None = None,
    initial_sync_error: Exception | None = None,
):
    """Build a backend far enough to run _background_init, without any I/O."""
    backend = MongoFilesystemBackend.__new__(MongoFilesystemBackend)
    backend.debug = False
    backend._prefix = ""
    backend._ready = threading.Event()
    backend.initial_sync_report = None
    backend.init_errors = []
    backend._index_provisioning_failed = False
    backend._initial_sync_failed = False
    backend._index_manager = MagicMock()
    if index_provision_error is not None:
        backend._index_manager.ensure_indexes.side_effect = index_provision_error
    backend._sync = MagicMock()
    if initial_sync_error is not None:
        backend._sync.run.side_effect = initial_sync_error
    else:
        backend._sync.run.return_value = SyncReport(seen=1, processed=1)
    backend._watcher = MagicMock()
    if watcher_start_error is not None:
        backend._watcher.start.side_effect = watcher_start_error
    backend._search = MagicMock()
    return backend


@pytest.mark.unit
class TestBackgroundInitReporting:
    def test_watcher_start_failure_is_recorded(self):
        """A watcher that never starts must surface, not just log.

        It is the quietest initialization failure: the collection looks correct
        and simply stops tracking S3, unlike a failed sync which shows up
        immediately as an empty collection. init_errors is what the e2e
        real_backend fixture gates on, so an unrecorded failure is invisible.
        """
        backend = _backend_with_stubs(RuntimeError("no SQS permissions"))
        backend._background_init()

        assert any("watcher start failed" in e for e in backend.init_errors), (
            backend.init_errors
        )
        assert "no SQS permissions" in " ".join(backend.init_errors)
        # Still ready: sync succeeded, so reads and search work on what synced.
        assert backend._ready.is_set()

    def test_clean_init_records_no_errors(self):
        backend = _backend_with_stubs()
        backend._background_init()

        assert backend.init_errors == []
        assert backend.initial_sync_report is not None
        assert backend.initial_sync_report.failed == 0
        assert backend._ready.is_set()


@pytest.mark.unit
class TestSearchSurfacesInitFailures:
    """grep/glob/ls must not return confidently-empty results after a fatal
    init failure.

    Before this fix, _wait_ready() only blocked until the ready event was
    set — it never checked whether provisioning or sync had actually
    succeeded, so a fatal init failure was recorded in init_errors but the
    search methods proceeded anyway and returned empty results indistinguishable
    from "nothing matched".
    """

    def test_grep_errors_when_index_provisioning_failed(self):
        backend = _backend_with_stubs(
            index_provision_error=RuntimeError("no search index permissions")
        )
        backend._background_init()

        result = backend.grep("query")

        assert result.error is not None
        assert "index" in result.error.lower()
        backend._search.grep.assert_not_called()
        backend._sync.run.assert_not_called()
        backend._watcher.start.assert_not_called()

    def test_glob_errors_when_initial_sync_failed(self):
        backend = _backend_with_stubs(initial_sync_error=RuntimeError("S3 unreachable"))
        backend._background_init()

        result = backend.glob("*.pdf")

        assert result.error is not None
        assert "sync" in result.error.lower()
        backend._search.glob.assert_not_called()

    def test_ls_succeeds_when_only_watcher_start_failed(self):
        """Watcher failure alone doesn't invalidate already-synced data."""
        backend = _backend_with_stubs(watcher_start_error=RuntimeError("no perms"))
        backend._background_init()

        backend._search.ls.return_value = "ls-result"
        result = backend.ls("docs/")

        assert result == "ls-result"


@pytest.mark.unit
def test_bucket_collection_and_prefix_scope(s3_bucket, mock_embedder, monkeypatch):
    client = mongomock.MongoClient()
    monkeypatch.setattr(
        "langchain_mongodb_deepagents_vfs.backend.pymongo.MongoClient",
        lambda *a, **kw: client,
    )
    monkeypatch.setattr(
        "langchain_mongodb_deepagents_vfs.backend.Embedder",
        lambda *a, **kw: mock_embedder,
    )
    monkeypatch.setattr(PollingWatcher, "start", lambda self: None)
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket="another-bucket")
    prefix = "projects/[資料]./"
    key = prefix + "docs/a.txt"
    sibling = "projects/other/docs/b.txt"
    s3.put_object(Bucket=s3_bucket, Key=key, Body=b"ocean coral")
    s3.put_object(Bucket=s3_bucket, Key=sibling, Body=b"ocean currents")
    s3.put_object(Bucket="another-bucket", Key=key, Body=b"ocean kelp")
    legacy = client.langchain_mongodb_deepagents_vfs.demo_chunks
    legacy.insert_one(
        {"source_path": prefix + "legacy.txt", "content": "ocean", "line_start": 0}
    )

    def open_backend(bucket, prefix):
        backend = MongoFilesystemBackend(
            s3_bucket_name=bucket,
            mongodb_connection_string="mongodb://unused",
            s3_prefix=prefix,
            debug=True,
        )
        backend._init_thread.join(timeout=10)
        assert backend._ready.is_set() and not backend.init_errors
        return backend

    whole = open_backend(s3_bucket, "")
    scoped = open_backend(s3_bucket, prefix)
    other = open_backend("another-bucket", prefix)
    assert whole._col == scoped._col != other._col
    assert legacy.count_documents({}) == 1
    assert scoped.initial_sync_report.skipped == 1
    assert {d["path"] for d in whole.grep("ocean").matches} == {key, sibling}
    assert [d["text"] for d in other.grep("ocean").matches] == ["ocean kelp"]
    assert [d["path"] for d in scoped.grep("ocean", path="/projects").matches] == [key]
    assert scoped.grep("ocean", path=sibling).error.startswith("[E5005]")
    assert [d["path"] for d in scoped.ls("projects").entries] == [prefix]
    assert [d["path"] for d in scoped.ls(prefix + "docs").entries] == [key]
    assert [d["path"] for d in scoped.glob("*.txt", path=prefix + "docs/").matches] == [
        key
    ]
    assert scoped.glob("**/*.txt", path="projects/other/").matches == []

    updated = prefix + "docs/new.txt"
    s3.put_object(Bucket=s3_bucket, Key=updated, Body=b"ocean waves")
    scoped._watcher._poll()
    assert {d["path"] for d in whole.grep("ocean").matches} == {key, sibling, updated}
    assert other._col.count_documents({"source_path": updated}) == 0
    assert (
        scoped._col.find_one({"source_path": updated})["source_path_hex"]
        == updated.encode().hex()
    )
