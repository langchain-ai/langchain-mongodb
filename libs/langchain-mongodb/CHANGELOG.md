# Changelog

---

## Unreleased

- Validate agent aggregation pipelines to reject write and server-side JavaScript
  operators and enforce configured collection boundaries in nested pipelines.
- Return errors from no-throw database helpers without exposing parser or driver details.

## Changes in version 0.12.2 (2026/12/16)

- Match `MongoDBDocStore.yield_keys` prefixes literally so punctuation in a
  prefix is not interpreted as a regular expression.
- Raise the minimum supported PyMongo version to `4.18.2`.

## Changes in version 0.12.0 (2026/08/24)

- Fix MongoDBStructuredQueryTranslator to convert LangChain's internal ISO 8601
  date/datetime representations ({"date": "YYYY-MM-DD", "type": "date"}) to
  Python datetime objects before passing filter values to MongoDB Atlas Vector
  Search. Previously, these dicts were passed through verbatim, causing an
  OperationFailure when filtering on date fields.

- Add support for auto-embeddings in retrievers:

  - `MongoDBAtlasHybridSearchRetriever`
  - `MongoDBAtlasParentDocumentRetriever`
  - `MongoDBAtlasSelfQueryRetriever`

- Add native reranking (`$rerank`) support to `MongoDBAtlasVectorSearch` and all
  retrievers. Pass `rerank_path`, `rerank_model`, and `num_docs_to_rerank` to any
  search method or retriever to re-rank candidates using the Voyage AI reranker
  before returning results. Requires MongoDB Atlas 8.3+ with Native Reranking
  enabled in Project Settings. The rerank score is also exposed as `rerankScore`
  in each returned document's metadata.

  **Note on models (as of public preview):** Only `rerank-2.5-lite` is backed by
  real GPUs. Other model names (`rerank-2.5`, `rerank-2`, `rerank-2-lite`) return
  a constant score of `0.5987` for all documents and should not be used until
  GPU support is confirmed.

## Changes in version 0.11.0 (2026/01/15)

- Add support for auto-embeddings in `MongoDBAtlasVectorSearch`.

## Changes in version 0.10.0 (2026/01/05)

- Bump langchain-core dependency for [CVE-2025-68664](https://nvd.nist.gov/vuln/detail/CVE-2025-68664).
- Add script to migrate checkpoint collections created before v0.2.2.
- Remove dependency of mongomock package.

## Changes in version 0.9.0 (2025/12/03)

- Add visualization support to `MongoDBGraphStore` with optional `langchain_mongodb[viz]`.
- Add `search_by_vector` method to `MongoDBAtlasVectorSearch`.
- Add support for passing additional vector index options to the vector search index definition and related functions.

## Changes in version 0.8.0 (2025/11/18)

- Update dependencies to align with LangChain 1.0, which is now the minimum supported version of LangChain.
  This includes adding `langchain_classic` as a dependency to support existing Retriever APIs.
- Drop support for Python 3.9.

## Changes in version 0.7.2 (2025/10/30)

- Pin LangChain version to < 1.0 to avoid compatibility issues while in pre-1.0.

## Changes in version 0.7.1 (2025/10/13)

- Only list authorized collections when listing collections.
- In retrievers that require it (e.g. hybrid, full-text), warn when no documents have a text_key.

## Changes in version 0.7.0 (2025/08/19)

- Support separate weights in hybrid retriever.
- Infer dimensions from embedding in auto-created index in ``MongoDBAtlasVectorSearch``
  if not provided and ``auto_create_index`` is set to ``True``.
- Add support for multiple fields in ``MongoDBAtlasFullTextSearchRetriever.search_field`` and
  ``MongoDBAtlasVectorSearch.text_key``.
- Add additional client metadata to ``collection`` objects consumed by ``langchain-mongodb``.
- Allow ``agent_toolkit`` parser to handle Python and JavaScript objects as part of the command to run.

## Changes in version 0.6.1 (2025/05/12)

- Improve robustness of `MongoDBDatabase.run`.

## Changes in version 0.6.1 (2025/04/16)

- Fixed a syntax error in a docstring.
- Fixed some incorrect typings.
- Added detail to README
- Added MongoDBDocStore to README.

## Changes in version 0.6 (2025/03/26)

- Added Natural language to MQL Database tool.
- Added `MongoDBAtlasSelfQueryRetriever`.
- Added logic for vector stores to optionally create vector search indexes.
- Added `close()` methods to classes to ensure proper cleanup of resources.
- Changed the default `batch_size` to 100 to align with resource constraints on
  AI model APIs.

## Changes in version 0.5 (2025/02/25)

- Added GraphRAG support via `MongoDBGraphStore`.

## Changes in version 0.4 (2025/01/09)

- Added support for `MongoDBRecordManager`.
- Added support for `MongoDBLoader`.
- Added support for `numpy 2.0`.
- Added zizmor GitHub Actions security scanning.
- Added local LLM support for testing.

## Changes in version 0.3 (2024/12/13)

- Added support for `MongoDBAtlasParentDocumentRetriever`.
- Migrated to https://github.com/langchain-ai/langchain-mongodb.

## Changes in version 0.2 (2024/09/13)

- Added support for `MongoDBAtlasFullTextSearchRetriever` and `MongoDBAtlasHybridSearchRetriever`.

## Changes in version 0.1 (2024/02/29)

- Initial release, added support for `MongoDBAtlasVectorSearch`.
