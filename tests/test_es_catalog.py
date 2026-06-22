"""Tests for Elasticsearch CatalogStore and EsDataCatalogLoader.

- TestElasticsearchCatalogStore: unit tests using local files only (no ES needed).
- TestEsDataCatalogLoader: integration tests against a local ES with index ``article_test``.
  Skipped automatically when ES is not reachable.
"""

import shutil
import tempfile

import pytest

from openchatbi.catalog.catalog_store import CatalogStore
from openchatbi.catalog.store.elasticsearch import ElasticsearchCatalogStore


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _make_store(tmp_dir: str) -> ElasticsearchCatalogStore:
    """Create a store backed by *tmp_dir*, ES engine disabled."""
    return ElasticsearchCatalogStore(
        data_path=tmp_dir,
        data_warehouse_config={"source_type": "elasticsearch", "uri": "http://localhost:9200"},
    )


def _es_available() -> bool:
    try:
        import warnings
        from elasticsearch import Elasticsearch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            client = Elasticsearch("http://localhost:9200")
            return client.ping()
    except Exception:
        return False


ES_AVAILABLE = _es_available()


# ==================================================================
# Unit tests — ElasticsearchCatalogStore (file-level, no ES needed)
# ==================================================================

class TestElasticsearchCatalogStore:

    @pytest.fixture(autouse=True)
    def setup_store(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _make_store(self.tmp)
        yield
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_is_subclass(self):
        assert isinstance(self.store, CatalogStore)

    def test_check_exists_empty(self):
        assert self.store.check_exists() is False

    def test_save_and_get_metadata(self):
        mapping = {
            "default.article_test": {
                "description": "test index",
                "mapping": {
                    "properties": {
                        "title": {"type": "text"},
                        "author": {"type": "keyword"},
                        "publish_date": {"type": "date"},
                    }
                },
            }
        }
        assert self.store.save_metadata(mapping) is True
        assert self.store.check_exists() is True

        # get all
        import json
        all_meta = self.store.get_metadata()
        print("\n===== ES METADATA =====")
        print(json.dumps(all_meta, indent=2, ensure_ascii=False, default=str))
        print("===== END =====")
        assert "default.article_test" in all_meta
        assert all_meta["default.article_test"]["mapping"]["properties"]["title"]["type"] == "text"

        # get single entity
        single = self.store.get_metadata(entity="default.article_test")
        assert single["mapping"]["properties"]["author"]["type"] == "keyword"

        # get by database
        db_meta = self.store.get_metadata(database="default")
        assert "default.article_test" in db_meta

        # non-existent
        assert self.store.get_metadata(entity="no_such_index") == {}

    def test_entity_list(self):
        self.store.save_metadata({
            "db.idx_a": {"mapping": {}},
            "db.idx_b": {"mapping": {}},
        })
        entities = self.store.get_entity_list()
        assert sorted(entities) == ["db.idx_a", "db.idx_b"]

    def test_save_and_get_query_examples(self):
        examples = [
            {"question": "How many articles?", "answer": '{"size": 0}'},
            {"question": "Find by author", "answer": '{"query": {"term": {"author": "test"}}}'},
        ]
        assert self.store.save_query_examples("article_test", examples, database="default") is True

        result = self.store.get_query_examples()
        assert len(result) == 2
        assert result[0][0] == "How many articles?"
        assert result[0][2] == ["default.article_test"]

        filtered = self.store.get_query_examples(entity="article_test", database="default")
        assert len(filtered) == 2

    def test_save_and_get_query_selection_examples(self):
        examples = [
            ("search articles by keyword", ["default.article_test"]),
            ("aggregate by date", ["default.article_test", "default.log_index"]),
        ]
        assert self.store.save_query_selection_examples(examples) is True

        result = self.store.get_query_selection_examples()
        assert len(result) == 2
        assert result[1][1] == ["default.article_test", "default.log_index"]

    def test_metadata_persistence_across_instances(self):
        self.store.save_metadata({"db.test_idx": {"mapping": {"properties": {}}}})

        store2 = _make_store(self.tmp)
        assert "db.test_idx" in store2.get_metadata()


# ==================================================================
# Integration tests — EsDataCatalogLoader (needs local ES)
# ==================================================================

@pytest.mark.skipif(not ES_AVAILABLE, reason="Local Elasticsearch not reachable")
class TestEsDataCatalogLoader:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmp = tempfile.mkdtemp()
        self.store = ElasticsearchCatalogStore(
            data_path=self.tmp,
            data_warehouse_config={
                "source_type": "elasticsearch",
                "uri": "http://localhost:9200",
                "include_entities": ["article_test"],
                "database_name": "default",
            },
        )
        yield
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_loader_fetches_and_saves(self):
        from openchatbi.catalog.loader.es_loader import EsDataCatalogLoader

        client = self.store.get_engine()
        loader = EsDataCatalogLoader(client, include_indices=["article_test"])
        if loader == None:
            raise Exception("Loader is None")

        mappings = loader.get_index_mappings()
        assert "article_test" in mappings
        print("\n===== article_test mapping =====")
        import json
        print(json.dumps(mappings["article_test"], indent=2, ensure_ascii=False))
        print("===== END =====")

        assert loader.save_to_catalog_store(self.store, database_name="default") is True
        assert self.store.check_exists() is True

        meta = self.store.get_metadata()
        print("\n===== stored metadata =====")
        print(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        print("===== END =====")
        assert "default.article_test" in meta
        assert "mapping" in meta["default.article_test"]

    def test_load_via_helper(self):
        from openchatbi.catalog.helper import load_catalog_from_data_warehouse

        result = load_catalog_from_data_warehouse(self.store)
        assert result is True
        assert self.store.check_exists() is True
        assert "default.article_test" in self.store.get_metadata()
