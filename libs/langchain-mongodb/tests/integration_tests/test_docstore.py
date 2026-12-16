from typing import List

from langchain_core.documents import Document
from pymongo import MongoClient

from langchain_mongodb.docstores import MongoDBDocStore

from ..utils import DB_NAME

COLLECTION_NAME = "langchain_test_docstore"


def test_docstore(client: MongoClient, technical_report_pages: List[Document]) -> None:
    db = client[DB_NAME]
    db.drop_collection(COLLECTION_NAME)
    clxn = db[COLLECTION_NAME]

    n_docs = len(technical_report_pages)
    assert clxn.count_documents({}) == 0
    docstore = MongoDBDocStore(collection=clxn)

    docstore.mset([(str(i), technical_report_pages[i]) for i in range(n_docs)])
    assert clxn.count_documents({}) == n_docs

    twenties = list(docstore.yield_keys(prefix="2"))
    assert len(twenties) == 11  # includes 2, 20, 21, ..., 29

    docstore.mdelete([str(i) for i in range(20, 30)] + ["2"])
    assert clxn.count_documents({}) == n_docs - 11
    assert set(docstore.mget(twenties)) == {None}

    sample = docstore.mget(["8", "16", "24", "36"])
    assert sample[2] is None
    assert all(isinstance(sample[i], Document) for i in [0, 1, 3])


def test_yield_keys_uses_literal_prefix(client: MongoClient) -> None:
    collection = client[DB_NAME][f"{COLLECTION_NAME}_literal_prefix"]
    collection.drop()
    store = MongoDBDocStore(collection=collection)
    keys = ["notes.v1", "notes.v1:entry", "notes-v1:entry"]
    store.mset([(key, Document(page_content="note")) for key in keys])

    assert set(store.yield_keys(prefix="notes.v1")) == set(keys[:2])
    assert set(store.yield_keys(prefix="notes")) == set(keys)
    assert set(store.yield_keys(prefix="")) == set(keys)
    assert set(store.yield_keys()) == set(keys)
