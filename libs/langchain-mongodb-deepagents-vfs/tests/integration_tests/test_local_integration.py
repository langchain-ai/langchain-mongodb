"""Integration tests for LocalFileSystemBackend with InitialSync and
PollingWatcher against mongomock (no real credentials)."""

from __future__ import annotations

import os

import pytest

from langchain_mongodb_deepagents_vfs.backends.base import DEFAULT_PREFIX
from langchain_mongodb_deepagents_vfs.backends.local import LocalFileSystemBackend
from langchain_mongodb_deepagents_vfs.sync import InitialSync
from langchain_mongodb_deepagents_vfs.watcher.polling import PollingWatcher


def _put(root, key: str, body: bytes) -> None:
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)


@pytest.mark.integration
class TestInitialSyncLocal:
    @pytest.fixture
    def local_store(self, tmp_path):
        _put(tmp_path, f"{DEFAULT_PREFIX}docs/a.txt", b"Content of A")
        _put(tmp_path, f"{DEFAULT_PREFIX}docs/b.txt", b"Content of B")
        _put(tmp_path, f"{DEFAULT_PREFIX}notes/c.md", b"# Notes\nContent of C")
        return LocalFileSystemBackend(tmp_path)

    def test_initial_sync_local_indexes_all(
        self, local_store, mongo_collection, mock_embedder, chunker
    ):
        """Every file under the prefix is chunked, embedded and stored with its ETag."""
        report = InitialSync(local_store, chunker, mock_embedder, mongo_collection).run(
            prefix=DEFAULT_PREFIX
        )
        expected = {
            f"{DEFAULT_PREFIX}docs/a.txt",
            f"{DEFAULT_PREFIX}docs/b.txt",
            f"{DEFAULT_PREFIX}notes/c.md",
        }
        assert report.seen == 3
        assert report.failed == 0
        assert set(mongo_collection.distinct("source_path")) == expected
        for key in expected:
            doc = mongo_collection.find_one({"source_path": key})
            assert doc["etag"] == local_store.get_etag(key)

    def test_initial_sync_local_skips_unchanged_on_restart(
        self, tmp_path, local_store, mongo_collection, mock_embedder, chunker
    ):
        """A restart re-embeds only the changed file, not the unchanged ones."""
        InitialSync(local_store, chunker, mock_embedder, mongo_collection).run(
            prefix=DEFAULT_PREFIX
        )
        calls_first = mock_embedder.embed_batch.call_count
        count_first = mongo_collection.count_documents({})
        assert calls_first > 0

        # Simulated restart: fresh backend and sync over the same directory.
        restarted = LocalFileSystemBackend(tmp_path)
        report = InitialSync(restarted, chunker, mock_embedder, mongo_collection).run(
            prefix=DEFAULT_PREFIX
        )
        assert report.skipped == report.seen == 3
        assert mock_embedder.embed_batch.call_count == calls_first
        assert mongo_collection.count_documents({}) == count_first

        # Change one file: only that one is re-embedded.
        restarted.write(f"{DEFAULT_PREFIX}docs/a.txt", b"Content of A, revised")
        mock_embedder.embed_batch.reset_mock()
        report = InitialSync(restarted, chunker, mock_embedder, mongo_collection).run(
            prefix=DEFAULT_PREFIX
        )
        assert report.seen == 3
        assert report.skipped == 2
        embedded = [
            chunk.content
            for call in mock_embedder.embed_batch.call_args_list
            for chunk in call.args[0]
        ]
        assert any("revised" in text for text in embedded)
        assert not any("Content of B" in text for text in embedded)
        assert not any("Content of C" in text for text in embedded)


@pytest.mark.integration
class TestPollingWatcherLocal:
    def test_polling_watcher_local_detects_create_update_delete(
        self, tmp_path, mongo_collection, mock_embedder, chunker
    ):
        """Successive polls pick up a create, an update and a delete on disk."""
        store = LocalFileSystemBackend(tmp_path)
        key = f"{DEFAULT_PREFIX}docs/f.txt"
        watcher = PollingWatcher(
            store, chunker, mock_embedder, mongo_collection, prefix=DEFAULT_PREFIX
        )

        watcher._poll()  # empty baseline
        assert mongo_collection.count_documents({}) == 0

        # create
        store.write(key, b"original content")
        watcher._poll()
        docs = list(mongo_collection.find({"source_path": key}))
        assert docs
        assert any("original content" in d["content"] for d in docs)
        assert {d["etag"] for d in docs} == {store.get_etag(key)}

        # update
        store.write(key, b"updated content here")
        watcher._poll()
        docs = list(mongo_collection.find({"source_path": key}))
        assert docs
        assert any("updated content here" in d["content"] for d in docs)
        assert not any("original content" in d["content"] for d in docs)
        assert {d["etag"] for d in docs} == {store.get_etag(key)}

        # delete
        os.remove(tmp_path / key)
        watcher._poll()
        assert mongo_collection.count_documents({"source_path": key}) == 0
        assert watcher.last_error is None
