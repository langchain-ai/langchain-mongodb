# Changelog

---

## Changes in version 0.5.0 (2026/12/17)

- Match namespace prefixes literally in `MongoDBStore.search()`, including
  labels that contain `*` or start with `$`.
- Match namespace parts literally in `MongoDBStore.list_namespaces()`: a part
  starting with `$` is no longer evaluated as a field path. `*` remains a
  wildcard there.
- Fix wildcard prefix and suffix matching in `MongoDBStore.list_namespaces()`.
  A suffix with a concrete part before a `*`, such as `("b", "*")`, previously
  matched nothing. Namespaces shorter than the prefix or suffix no longer match,
  so `prefix=("a", "*")` no longer returns `("a",)`.

## Changes in version 0.4.1 (2026/11/17)

- Coerce item keys to `str` in `MongoDBStore.get()`, `delete()`, and `batch()`,
  consistent with `BaseStore`.
- Require `pymongo>=4.18.2`.

## Changes in version 0.4.0 (2026/09/04)

- Fix `create_vector_index_config` so `AutoEmbeddings` indexes can be configured
  without explicitly passing similarity.
- Add native reranking (`$rerank`) support to `MongoDBStore.search()`. Pass a
  `RerankConfig` to the `MongoDBStore` constructor to enable reranking of vector
  search results using the Voyage AI reranker. Requires MongoDB Atlas 8.3+,
  Native Reranking enabled in Atlas Project Settings, and a Voyage AI API key
  configured in Atlas. Runs entirely server-side — no Voyage AI client dependency
  is needed.
- Require Python >=3.11 (dropped support for Python 3.10, which reached End of Life this Fall).

## Changes in version 0.3.0 (2026/05/11)
- Fix possible multikey index collision on namespace arrays.
- Reject MQL operator keys (any key containing a "$") in filter dicts.
## Changes in version 0.2.0 (2026/01/15)
- Adds support for semantic search with Automated embedding in Vector search (for public preview on MongoDB Community).
## Changes in version 0.1.1 (2025/11/13)
- Bumps minimum version of langgraph-checkpoint to 3.0 to address the Remode Code Execution CVE in JsonPlusSerializer's "json" mode, described [here](https://osv.dev/vulnerability/GHSA-wwqv-p2pp-99h5).
- Only lists authorized collections when listing collections.
## Changes in version 0.1.0 (2025/08/20)
- Add additional client metadata to ``collection`` objects consumed by ``langgraph-store-mongodb``.
- Improve testing.
## Changes in version 0.0.1 (2025/05/09)
- Initial release, added support for `MongoDBStore`.
