import os
import time
from collections.abc import Generator
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from bson import SON
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_mongodb.embeddings import AutoEmbeddings
from langgraph.store.base import (
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    TTLConfig,
)
from pymongo import DeleteOne, MongoClient, UpdateOne
from pymongo.collection import Collection

from langgraph.store.mongodb import (
    MongoDBStore,
    create_vector_index_config,
)

MONGODB_URI = os.environ.get(
    "MONGODB_URI", "mongodb://localhost:27017?directConnection=true"
)
DB_NAME = os.environ.get("DB_NAME", "langgraph-test")
COLLECTION_NAME = "long_term_memory"


t0 = (datetime(2025, 4, 7, 17, 29, 10, 0),)


@pytest.fixture
def store() -> Generator:
    """Create a simple store following that in base's test_list_namespaces_basic"""
    client: MongoClient = MongoClient(MONGODB_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    collection.delete_many({})
    collection.drop_indexes()

    mdbstore = MongoDBStore(
        collection,
        ttl_config=TTLConfig(default_ttl=3600, refresh_on_read=True),
    )

    namespaces = [
        ("a", "b", "c"),
        ("a", "b", "d", "e"),
        ("a", "b", "d", "i"),
        ("a", "b", "f"),
        ("a", "c", "f"),
        ("b", "a", "f"),
        ("users", "123"),
        ("users", "456", "settings"),
        ("admin", "users", "789"),
    ]
    for i, ns in enumerate(namespaces):
        mdbstore.put(namespace=ns, key=f"id_{i}", value={"data": f"value_{i:02d}"})

    yield mdbstore

    if client:
        client.close()


def test_list_namespaces(store: MongoDBStore) -> None:
    result = store.list_namespaces(prefix=("a", "b"))
    expected = [
        ("a", "b", "c"),
        ("a", "b", "d", "e"),
        ("a", "b", "d", "i"),
        ("a", "b", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(suffix=("f",))
    expected = [
        ("a", "b", "f"),
        ("a", "c", "f"),
        ("b", "a", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("a",), suffix=("f",))
    expected = [
        ("a", "b", "f"),
        ("a", "c", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(
        prefix=("a",),
        suffix=(
            "b",
            "f",
        ),
    )
    expected = [("a", "b", "f")]
    assert sorted(result) == sorted(expected)

    # Test max_depth and deduplication
    result = store.list_namespaces(prefix=("a", "b"), max_depth=3)
    expected = [
        ("a", "b", "c"),
        ("a", "b", "d"),
        ("a", "b", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("a", "*", "f"))
    expected = [
        ("a", "b", "f"),
        ("a", "c", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("*", "*", "f"))
    expected = [("a", "c", "f"), ("b", "a", "f"), ("a", "b", "f")]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(suffix=("*", "f"))
    expected = [
        ("a", "b", "f"),
        ("a", "c", "f"),
        ("b", "a", "f"),
    ]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("a", "b"), suffix=("d", "i"))
    expected = [("a", "b", "d", "i")]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("a", "b"), suffix=("i",))
    expected = [("a", "b", "d", "i")]
    assert sorted(result) == sorted(expected)

    result = store.list_namespaces(prefix=("nonexistent",))
    assert result == []

    result = store.list_namespaces()
    assert len(result) == store.collection.count_documents({})


def test_get(store: MongoDBStore) -> None:
    result = store.get(namespace=("a", "b", "d", "i"), key="id_2")
    assert isinstance(result, Item)
    assert result.updated_at > result.created_at
    assert result.value == {"data": f"value_{2:02d}"}

    result = store.get(namespace=("a", "b", "d", "i"), key="id-2")
    assert result is None

    result = store.get(namespace=tuple(), key="id_2")
    assert result is None

    result = store.get(namespace=("a", "b", "d", "i"), key="")
    assert result is None

    # Test case: refresh_ttl is False
    result = store.collection.find_one(dict(namespace=["a", "b", "d", "i"], key="id_2"))
    assert result is not None
    expected_updated_at = result["updated_at"]

    result = store.get(namespace=("a", "b", "d", "i"), key="id_2", refresh_ttl=False)
    assert result is not None
    assert result.updated_at == expected_updated_at


def test_ttl() -> None:
    namespace = ("a", "b", "c", "d", "e")
    key = "thread"
    value = {"human": "What is the weather in SF?", "ai": "It's always sunny in SF."}

    # refresh_on_read is True
    with MongoDBStore.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        ttl_config=TTLConfig(default_ttl=3600, refresh_on_read=True),
    ) as store:
        store.collection.delete_many({})
        store.put(namespace=namespace, key=key, value=value)
        res = store.collection.find_one({})
        assert res is not None
        orig_updated_at = res["updated_at"]
        # Add a delay to ensure a different timestamp.
        time.sleep(0.1)
        res = store.get(namespace=namespace, key=key)
        assert res is not None
        found = store.collection.find_one({})
        assert found is not None
        new_updated_at = found["updated_at"]
        assert new_updated_at > orig_updated_at
        assert res.updated_at == new_updated_at

    # refresh_on_read is False
    with MongoDBStore.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        ttl_config=TTLConfig(default_ttl=3600, refresh_on_read=False),
    ) as store:
        store.collection.delete_many({})
        store.put(namespace=namespace, key=key, value=value)
        found = store.collection.find_one({})
        assert found is not None
        orig_updated_at = found["updated_at"]
        # Add a delay to ensure a different timestamp.
        time.sleep(0.1)
        res = store.get(namespace=namespace, key=key)
        assert res is not None
        found = store.collection.find_one({})
        assert found is not None
        new_updated_at = found["updated_at"]
        assert new_updated_at == orig_updated_at
        assert res.updated_at == new_updated_at

    # ttl_config is None
    with MongoDBStore.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        ttl_config=None,
    ) as store:
        store.collection.delete_many({})
        store.put(namespace=namespace, key=key, value=value)
        found = store.collection.find_one({})
        assert found is not None
        orig_updated_at = found["updated_at"]
        # Add a delay to ensure a different timestamp.
        time.sleep(0.1)
        res = store.get(namespace=namespace, key=key)
        assert res is not None
        found = store.collection.find_one({})
        assert found is not None
        new_updated_at = found["updated_at"]
        assert new_updated_at > orig_updated_at
        assert res.updated_at == new_updated_at

    # refresh_on_read is True but refresh_ttl=False in get()
    with MongoDBStore.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        ttl_config=TTLConfig(default_ttl=3600, refresh_on_read=True),
    ) as store:
        store.collection.delete_many({})
        store.put(namespace=namespace, key=key, value=value)
        found = store.collection.find_one({})
        assert found is not None
        orig_updated_at = found["updated_at"]
        # Add a delay to ensure a different timestamp.
        time.sleep(0.1)
        res = store.get(refresh_ttl=False, namespace=namespace, key=key)
        assert res is not None
        found = store.collection.find_one({})
        assert found is not None
        new_updated_at = found["updated_at"]
        assert new_updated_at == orig_updated_at
        assert res.updated_at == new_updated_at


def test_put(store: MongoDBStore) -> None:
    n = store.collection.count_documents({})
    store.put(namespace=("a",), key=f"id_{n}", value={"data": f"value_{n:02d}"})
    assert store.collection.count_documents({}) == n + 1
    store.put(namespace=("a",), key=f"id_{n}", value={"data": f"value_{n:02d}"})
    assert store.collection.count_documents({}) == n + 1

    # Include one that includes index arg
    store.put(("a",), "idx", {"data": "val"}, index=["data"])


def test_put_no_multikey_collision(store: MongoDBStore) -> None:
    """Regression test for INTPYTHON-948.

    namespace is stored as an array; indexing it directly creates a multikey
    index whose entries are individual elements, so two documents that share
    any element (e.g. "users" or "preferences") and have the same key would
    collide.  The fix stores a joined namespace_str and indexes that instead.
    """
    store.put(("users", "alice", "preferences"), "food", {"likes": "pizza"})
    store.put(("users", "bob", "preferences"), "food", {"likes": "tacos"})

    alice = store.get(("users", "alice", "preferences"), "food")
    bob = store.get(("users", "bob", "preferences"), "food")
    assert alice is not None and alice.value == {"likes": "pizza"}
    assert bob is not None and bob.value == {"likes": "tacos"}


def test_namespace_separator_collision_raises(store: MongoDBStore) -> None:
    """Namespace parts containing the separator or empty parts must be rejected.

    Allowing them would make the namespace_str join non-injective:
    e.g. ('a/b', 'c') and ('a', 'b/c') both map to 'a/b/c' with sep='/'.
    Empty parts cause the same problem: ('a', '', 'b') maps to 'a//b',
    which collides with any other tuple that also joins to 'a//b'.
    """
    sep = store.sep
    bad_namespace = (f"a{sep}b", "c")
    empty_namespace = ("a", "", "b")

    for ns in (bad_namespace, empty_namespace):
        with pytest.raises(ValueError):
            store.put(ns, "key", {"v": 1})

        with pytest.raises(ValueError):
            store.get(ns, "key")

        with pytest.raises(ValueError):
            store.delete(ns, "key")

        with pytest.raises(ValueError):
            store.batch([PutOp(namespace=ns, key="key", value={"v": 1})])


def test_non_string_key(store: MongoDBStore) -> None:
    """Keys are coerced with str(), consistent with BaseStore."""
    ns = ("a", "b", "c")
    n_items = store.collection.count_documents({})

    for key in ({"$ne": "id_x"}, ["id_0"], None):
        assert store.get(ns, key) is None  # type: ignore[arg-type]
        assert store.batch([GetOp(namespace=ns, key=key)]) == [None]  # type: ignore[arg-type]
        store.delete(ns, key)  # type: ignore[arg-type]
        store.batch([PutOp(namespace=ns, key=key, value=None)])  # type: ignore[arg-type]
        assert store.collection.count_documents({}) == n_items

        store.batch([PutOp(namespace=ns, key=key, value={"v": 1})])  # type: ignore[arg-type]
        item = store.get(ns, str(key))
        assert item is not None and item.key == str(key)
        coerced = store.get(ns, key)  # type: ignore[arg-type]
        assert coerced is not None and coerced.value == item.value == {"v": 1}
        store.batch([PutOp(namespace=ns, key=key, value=None)])  # type: ignore[arg-type]
        assert store.collection.count_documents({}) == n_items

    store.put(ns, 7, {"v": 7})  # type: ignore[arg-type]
    item = store.get(ns, 7)  # type: ignore[arg-type]
    assert item is not None and item.key == "7"
    store.delete(ns, 7)  # type: ignore[arg-type]
    assert store.get(ns, "7") is None


def test_delete(store: MongoDBStore) -> None:
    n_items = store.collection.count_documents({})
    store.delete(namespace=("a", "b", "c"), key="id_0")
    assert store.collection.count_documents({}) == n_items - 1
    store.delete(namespace=("a", "b", "c"), key="id_0")
    assert store.collection.count_documents({}) == n_items - 1


def test_batch() -> None:
    """Simple demonstration of order of batch operations.

    Read operations, regardless of their order in the list of operations,
    act on the state of the database at the beginning of the batch.
    These include GetOp SearchOp, and ListNamespacesOp.

    Write operations are applied only *after* reads!

    Cases:
    PutOp
    GetOp
    ListNameSpaces after PutOp
    PutOp as delete after PutOp

    raises:
    match_condition stuff

    - check state after ops in different order
    """
    namespace = ("a", "b", "c", "d", "e")
    key = "thread"
    value = {"human": "What is the weather in SF?", "ai": "It's always sunny in SF."}

    op_put = PutOp(namespace=namespace, key=key, value=value)
    op_del = PutOp(namespace=namespace, key=key, value=None)
    op_get = GetOp(namespace=namespace, key=key)
    cond_pre = MatchCondition(match_type="prefix", path=("a", "b"))
    cond_suf = MatchCondition(match_type="suffix", path=("d", "e"))
    op_list = ListNamespacesOp(match_conditions=(cond_pre, cond_suf))

    with MongoDBStore.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        ttl_config=TTLConfig(default_ttl=3600, refresh_on_read=True),
    ) as store:
        # 1. Put 1, read it, list namespaces, and delete one item.
        #   => not any(results)
        store.collection.delete_many({})
        n_ops = 4
        results = store.batch([op_put, op_get, op_list, op_del])
        assert store.collection.count_documents({}) == 0
        assert len(results) == n_ops
        assert not any(results)

        # 2. delete, put, get
        # => not any(results)
        n_ops = 3
        results = store.batch([op_get, op_del, op_put])
        assert store.collection.count_documents({}) == 1
        assert len(results) == n_ops
        assert not any(results)

        # 3. delete, put, get
        # => get sees item from put in previous batch
        n_ops = 2
        results = store.batch([op_del, op_get, op_list])
        assert results[0] is None
        assert isinstance(results[1], Item)
        assert isinstance(results[2], list) and isinstance(results[2][0], tuple)


def test_search_basic(store: MongoDBStore) -> None:
    result = store.search(("a", "b"))
    assert len(result) == 4
    assert all(isinstance(res, Item) for res in result)

    namespace = ("a", "b", "c")
    store.put(namespace=namespace, key="id_foo", value={"data": "value_foo"})
    result = store.search(namespace, filter={"data": "value_foo"})
    assert len(result) == 1


@pytest.mark.parametrize("label", ["*", "$draft"])
def test_search_matches_literal_namespace_labels(
    store: MongoDBStore, label: str
) -> None:
    namespace = ("a", label)
    child = (*namespace, "notes")
    store.put(namespace=namespace, key="parent", value={"data": "parent"})
    store.put(namespace=child, key="child", value={"data": "child"})

    assert {item.namespace for item in store.search(namespace)} == {namespace, child}


@pytest.mark.parametrize(
    "suffix, expected",
    [
        (("b", "*"), {("a", "b", "c"), ("a", "b", "f")}),
        (("a", "*", "f"), {("a", "b", "f"), ("a", "c", "f")}),
        (("*", "d", "*"), {("a", "b", "d", "e"), ("a", "b", "d", "i")}),
        (("*", "f"), {("a", "b", "f"), ("a", "c", "f"), ("b", "a", "f")}),
        # ("users", "123") is shorter than the suffix, so it cannot match.
        (("123", "*", "*"), set()),
    ],
)
def test_list_namespaces_suffix_wildcards(
    store: MongoDBStore, suffix: tuple[str, ...], expected: set[tuple[str, ...]]
) -> None:
    """A "*" in a suffix matches any single part at that position."""
    assert set(store.list_namespaces(suffix=suffix)) == expected


@pytest.mark.parametrize(
    "prefix, expected",
    [
        (("users", "*"), {("users", "123"), ("users", "456", "settings")}),
        (("a", "*", "f"), {("a", "b", "f"), ("a", "c", "f")}),
        (
            ("*", "b"),
            {
                ("a", "b", "c"),
                ("a", "b", "d", "e"),
                ("a", "b", "d", "i"),
                ("a", "b", "f"),
            },
        ),
        # ("users", "123") is shorter than the prefix, so it cannot match.
        (("users", "*", "*"), {("users", "456", "settings")}),
        (("*", "*", "*", "*"), {("a", "b", "d", "e"), ("a", "b", "d", "i")}),
    ],
)
def test_list_namespaces_prefix_wildcards(
    store: MongoDBStore, prefix: tuple[str, ...], expected: set[tuple[str, ...]]
) -> None:
    """A "*" in a prefix matches exactly one part, so shorter namespaces don't match."""
    assert set(store.list_namespaces(prefix=prefix)) == expected


def test_list_namespaces_matches_dollar_labels_literally(store: MongoDBStore) -> None:
    """A namespace part starting with ``$`` is data, not a field path."""
    namespace = ("a", "$draft", "notes")
    store.put(namespace=namespace, key="k", value={"data": "x"})
    # A field named "draft" would be what "$draft" resolves to if not literal.
    store.collection.update_many({}, {"$set": {"draft": "b"}})

    # Plain prefix and suffix
    assert store.list_namespaces(prefix=("a", "$draft")) == [namespace]
    assert store.list_namespaces(suffix=("$draft", "notes")) == [namespace]
    # Wildcards still work alongside a literal "$" part
    assert store.list_namespaces(prefix=("*", "$draft")) == [namespace]
    assert store.list_namespaces(prefix=("a", "*", "notes")) == [namespace]
    # "$draft" must not match the unrelated value of the "draft" field
    assert store.list_namespaces(prefix=("a", "$draft", "$draft")) == []
    assert store.list_namespaces(prefix=("$draft",)) == []


def test_search_rejects_mql_operator_keys(store: MongoDBStore) -> None:
    # nested operator value — $exists bypass leaks all docs
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"user_id": {"$exists": True}})
    # $ne leaks other tenants' data
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"user_id": {"$ne": "alice"}})
    # $gt bypasses numeric filter
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"step": {"$gt": 0}})
    # $in enumerates across tenants
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"user_id": {"$in": ["alice", "bob"]}})
    # $regex pattern match
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"status": {"$regex": ".*"}})
    # top-level $where injection
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"$where": "sleep(1000)"})
    # top-level $or injection
    with pytest.raises(ValueError, match="MongoDB operator keys are not allowed"):
        store.search(("a",), filter={"$or": [{"user_id": "alice"}]})


def test_search_filter_normal_behavior(store: MongoDBStore) -> None:
    """Safe filters — including nested dicts with non-$ keys — work unchanged after the patch."""
    ns = ("users", "filter-test")
    store.put(ns, "alice-0", {"user_id": "alice", "step": 0})
    store.put(ns, "alice-1", {"user_id": "alice", "step": 1})
    store.put(ns, "bob-0", {"user_id": "bob", "step": 0})
    store.put(ns, "bob-1", {"user_id": "bob", "step": 1})

    # no filter: returns all items in namespace
    assert len(store.search(ns)) == 4

    # string scalar filter: only alice's items
    results = store.search(ns, filter={"user_id": "alice"})
    assert len(results) == 2
    assert all(r.value["user_id"] == "alice" for r in results)

    # numeric scalar filter: step==0 across both users
    results = store.search(ns, filter={"step": 0})
    assert len(results) == 2
    assert all(r.value["step"] == 0 for r in results)

    # multiple scalar filters (AND): alice AND step==1
    results = store.search(ns, filter={"user_id": "alice", "step": 1})
    assert len(results) == 1
    assert results[0].value["user_id"] == "alice" and results[0].value["step"] == 1

    # no match returns empty list
    results = store.search(ns, filter={"user_id": "charlie"})
    assert len(results) == 0

    # namespace isolation: different namespace returns empty
    results = store.search(("other", "ns"), filter={"user_id": "alice"})
    assert len(results) == 0

    # nested dict with safe (non-$) keys is allowed — not rejected as injection
    store.put(
        ns,
        "alice-meta",
        {"user_id": "alice", "meta": {"source": "api", "version": "v1"}},
    )
    results = store.search(ns, filter={"meta": {"source": "api", "version": "v1"}})
    assert len(results) == 1
    assert results[0].value["user_id"] == "alice"


# ---------------------------------------------------------------------------
# INTPYTHON-957: upgrade path from the legacy (namespace, key) multikey index
# to the new (namespace_str, key) unique index, plus namespace_str backfill.
# ---------------------------------------------------------------------------

LEGACY_COLLECTION_NAME = "long_term_memory_legacy"

NS_KEY = SON([("namespace", 1), ("key", 1)])
NS_STR_KEY = SON([("namespace_str", 1), ("key", 1)])


@pytest.fixture
def legacy_collection() -> Generator:
    """A clean collection for legacy/upgrade tests, isolated from the shared fixture."""
    client: MongoClient = MongoClient(MONGODB_URI)
    collection = client[DB_NAME][LEGACY_COLLECTION_NAME]
    collection.delete_many({})
    collection.drop_indexes()
    try:
        yield collection
    finally:
        collection.delete_many({})
        collection.drop_indexes()
        client.close()


def _index_by_key(collection, key_pattern):  # type: ignore[no-untyped-def]
    return next(
        (idx for idx in collection.list_indexes() if idx["key"] == key_pattern), None
    )


def test_upgrade_from_legacy_index(legacy_collection) -> None:  # type: ignore[no-untyped-def]
    """Existing collection with the legacy (namespace, key) unique multikey index
    and pre-existing documents lacking namespace_str should be migrated on init:

    - Every legacy document gains namespace_str = "/".join(namespace).
    - The legacy (namespace, key) index is dropped.
    - A unique (namespace_str, key) index is created.
    - Reads and writes against the migrated docs work correctly.
    """
    legacy_collection.create_index([("namespace", 1), ("key", 1)], unique=True)

    now = datetime.now()
    legacy_docs = [
        {
            "namespace": list(ns),
            "key": key,
            "value": value,
            "created_at": now,
            "updated_at": now,
        }
        for ns, key, value in [
            (("users", "alice", "preferences"), "food", {"likes": "pizza"}),
            (("users", "bob"), "profile", {"name": "Bob"}),
            (("admin",), "root", {"role": "superuser"}),
            (("a", "b", "c"), "x", {"v": 1}),
        ]
    ]
    legacy_collection.insert_many(legacy_docs)
    assert legacy_collection.count_documents({"namespace_str": {"$exists": True}}) == 0

    store = MongoDBStore(legacy_collection)

    # Every doc backfilled.
    assert legacy_collection.count_documents({"namespace_str": {"$exists": False}}) == 0
    for doc in legacy_collection.find({}):
        assert doc["namespace_str"] == "/".join(doc["namespace"])

    # Legacy index gone, new unique index present.
    assert _index_by_key(legacy_collection, NS_KEY) is None
    new_idx = _index_by_key(legacy_collection, NS_STR_KEY)
    assert new_idx is not None
    assert new_idx.get("unique") is True

    # Reads return the original values.
    alice = store.get(("users", "alice", "preferences"), "food")
    assert alice is not None and alice.value == {"likes": "pizza"}

    # Writes against a legacy (namespace, key) update in place rather than insert,
    # proving uniqueness now keys off namespace_str.
    n_before = legacy_collection.count_documents({})
    store.put(("a", "b", "c"), "x", {"v": 2})
    assert legacy_collection.count_documents({}) == n_before
    updated = store.get(("a", "b", "c"), "x")
    assert updated is not None and updated.value == {"v": 2}


def test_upgrade_with_conflicting_non_unique_index(legacy_collection) -> None:  # type: ignore[no-untyped-def]
    """A pre-existing non-unique (namespace_str, key) index should be dropped
    and replaced with the unique variant on init."""
    legacy_collection.create_index([("namespace_str", 1), ("key", 1)], unique=False)

    pre = _index_by_key(legacy_collection, NS_STR_KEY)
    assert pre is not None and not pre.get("unique", False)

    MongoDBStore(legacy_collection)

    # Exactly one index on (namespace_str, key), and it must be unique.
    matches = [
        idx for idx in legacy_collection.list_indexes() if idx["key"] == NS_STR_KEY
    ]
    assert len(matches) == 1
    assert matches[0].get("unique") is True


def test_upgrade_idempotent(legacy_collection) -> None:  # type: ignore[no-untyped-def]
    """Re-initializing MongoDBStore against an already-migrated collection
    should be a no-op: no doc changes, no index churn."""
    legacy_collection.create_index([("namespace", 1), ("key", 1)], unique=True)
    now = datetime.now()
    legacy_collection.insert_many(
        [
            {
                "namespace": ["users", "alice"],
                "key": "k",
                "value": {"v": 1},
                "created_at": now,
                "updated_at": now,
            },
            {
                "namespace": ["a", "b"],
                "key": "k",
                "value": {"v": 2},
                "created_at": now,
                "updated_at": now,
            },
        ]
    )

    MongoDBStore(legacy_collection)

    docs_after_first = sorted(
        (
            (d["namespace_str"], d["key"], d["value"])
            for d in legacy_collection.find({})
        ),
    )
    indexes_after_first = sorted(
        (idx["name"], dict(idx["key"]), idx.get("unique", False))
        for idx in legacy_collection.list_indexes()
    )

    MongoDBStore(legacy_collection)

    docs_after_second = sorted(
        (
            (d["namespace_str"], d["key"], d["value"])
            for d in legacy_collection.find({})
        ),
    )
    indexes_after_second = sorted(
        (idx["name"], dict(idx["key"]), idx.get("unique", False))
        for idx in legacy_collection.list_indexes()
    )

    assert docs_after_first == docs_after_second
    assert indexes_after_first == indexes_after_second


# ---------------------------------------------------------------------------
# Issue #479: puts that are not indexed (index=False, or value lacks the
# configured index field) must not break the batch. Offline, mocked Collection.
# ---------------------------------------------------------------------------

EMBED_DIMS = 8


@pytest.fixture(
    params=[DeterministicFakeEmbedding(size=EMBED_DIMS), AutoEmbeddings("voyage-4")],
    ids=["vectors", "autoembedding"],
)
def indexed_store(request: pytest.FixtureRequest) -> MongoDBStore:
    collection = MagicMock(spec=Collection)
    collection.list_indexes.return_value = []
    collection.find.return_value = []
    collection.list_search_indexes.return_value = [{"name": "vector_index"}]
    return MongoDBStore(
        collection,
        index_config=create_vector_index_config(
            dims=EMBED_DIMS, embed=request.param, fields=["text"], filters=[]
        ),
    )


def _written(store: MongoDBStore) -> list[Any]:
    store.collection.bulk_write.assert_called_once()  # type: ignore[attr-defined]
    return store.collection.bulk_write.call_args.args[0]  # type: ignore[attr-defined]


def _upserts(store: MongoDBStore) -> dict[str, dict[str, Any]]:
    upserts: dict[str, dict[str, Any]] = {}
    for w in _written(store):
        if isinstance(w, UpdateOne):
            update: Any = w._doc
            upserts[w._filter["key"]] = update["$set"]
    return upserts


def _expected_embedding(store: MongoDBStore, text: str) -> Any:
    if store._is_autoembedding:
        return text
    embeddings: Embeddings = store.embeddings
    return embeddings.embed_documents([text])[0]


def test_put_index_false_not_embedded(indexed_store: MongoDBStore) -> None:
    indexed_store.put(("docs",), "k", {"text": "hello"}, index=False)
    upserts = _upserts(indexed_store)
    assert list(upserts) == ["k"]
    assert upserts["k"]["value"] == {"text": "hello"}
    assert indexed_store._embedding_key not in upserts["k"]


def test_put_missing_index_field_not_embedded(indexed_store: MongoDBStore) -> None:
    indexed_store.put(("docs",), "k", {"title": "no text field"})
    upserts = _upserts(indexed_store)
    assert list(upserts) == ["k"]
    assert upserts["k"]["value"] == {"title": "no text field"}
    assert indexed_store._embedding_key not in upserts["k"]


MIXED_OPS = [
    PutOp(("docs",), "skip", {"text": "not indexed"}, index=False),
    PutOp(("docs",), "missing", {"title": "no text field"}),
    PutOp(("docs",), "indexed", {"text": "embed me"}),
    PutOp(("docs",), "gone", None),
]


def _assert_mixed_writes(store: MongoDBStore) -> None:
    writes = _written(store)
    assert len(writes) == len(MIXED_OPS)
    assert sum(isinstance(w, DeleteOne) for w in writes) == 1
    upserts = _upserts(store)
    assert set(upserts) == {"skip", "missing", "indexed"}
    assert all(u["namespace_prefix"] == ["docs"] for u in upserts.values())
    key = store._embedding_key
    assert upserts["indexed"][key] == _expected_embedding(store, "embed me")
    assert key not in upserts["skip"]
    assert key not in upserts["missing"]


def test_batch_mixed_index_eligibility(indexed_store: MongoDBStore) -> None:
    indexed_store.batch(MIXED_OPS)
    _assert_mixed_writes(indexed_store)


async def test_abatch_mixed_index_eligibility(indexed_store: MongoDBStore) -> None:
    await indexed_store.abatch(MIXED_OPS)
    _assert_mixed_writes(indexed_store)
