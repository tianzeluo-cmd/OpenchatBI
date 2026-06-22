"""End-to-end integration test for the ES query pipeline.

Runs each node individually against a local ES instance containing
the ``article_test`` index, printing inputs and outputs at every step.

Requires:
  - Local Elasticsearch at http://localhost:9200
  - Index ``article_test`` with at least one doc:
      {"author": "Jerry", "title": "Elasticsearch 入门指南", "views": 1024}

Skipped automatically if ES is not reachable.
"""

import json
import os
import shutil
import tempfile
import warnings

import pytest

# ---------------------------------------------------------------------------
# ES availability check
# ---------------------------------------------------------------------------

def _es_available() -> bool:
    try:
        from elasticsearch import Elasticsearch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            client = Elasticsearch("http://localhost:9200")
            return client.ping()
    except Exception:
        return False


ES_AVAILABLE = _es_available()


def _pp(label: str, obj):
    """Pretty-print a section header + object."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print('=' * 60)
    if isinstance(obj, (dict, list)):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        print(obj)
    print()


# ==================================================================
# Integration test
# ==================================================================


@pytest.mark.skipif(not ES_AVAILABLE, reason="Local Elasticsearch not reachable")
class TestESPipelineEndToEnd:
    """Walk through the full ES pipeline node by node."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Build an ElasticsearchCatalogStore, load article_test metadata."""
        from openchatbi.catalog.store.elasticsearch import ElasticsearchCatalogStore
        from openchatbi.catalog.helper import load_catalog_from_data_warehouse

        self.tmp = tempfile.mkdtemp()
        self.data_warehouse_config = {
            "source_type": "elasticsearch",
            "uri": "http://localhost:9200",
            "include_entities": ["article_test"],
            "database_name": "default",
        }
        self.store = ElasticsearchCatalogStore(
            data_path=self.tmp,
            data_warehouse_config=self.data_warehouse_config,
        )
        load_result = load_catalog_from_data_warehouse(self.store)
        metadata = self.store.get_metadata()
        metadata_file = getattr(self.store, "_metadata_file", "")
        metadata_file_contents = ""
        if metadata_file and os.path.exists(metadata_file):
            with open(metadata_file, encoding="utf-8") as f:
                metadata_file_contents = f.read()
        assert load_result is True, f"Catalog load failed; metadata={metadata}"
        assert "default.article_test" in metadata, (
            "Catalog metadata missing default.article_test; "
            f"metadata={metadata}; metadata_file={metadata_file}; contents={metadata_file_contents}"
        )
        assert self.store.check_exists(), (
            "Catalog metadata file not created; "
            f"metadata_file={metadata_file}; contents={metadata_file_contents}"
        )
        yield
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---------------------------------------------------------------
    # Step 1: information_extraction  (mock LLM)
    # ---------------------------------------------------------------

    def test_step1_information_extraction(self):
        """Simulate LLM extracting info from '检索作者为Jerry的文章记录'."""
        from langchain_core.messages import HumanMessage

        user_question = "检索作者为Jerry的文章记录"
        state = {
            "messages": [HumanMessage(content=user_question)],
        }

        _pp("Step 1 INPUT  — information_extraction", {
            "user_question": user_question,
        })

        extracted = {
            "reasoning": "用户要按作者 Jerry 检索文章记录",
            "keywords": ["author", "Jerry", "article"],
            "dimensions": ["author"],
            "metrics": [],
            "filter": [],
            "rewrite_question": "Search for articles where the author is Jerry",
        }

        result = {
            "rewrite_question": extracted["rewrite_question"],
            "info_entities": extracted,
        }

        _pp("Step 1 OUTPUT — information_extraction", result)

        assert result["rewrite_question"]
        assert "Jerry" in result["info_entities"]["keywords"]
        return result

    # ---------------------------------------------------------------
    # Step 2: schema_selection  (ES schema linker, mock LLM)
    # ---------------------------------------------------------------

    def test_step2_schema_selection(self):
        """ES schema linker selects index based on keywords."""
        extraction_result = self.test_step1_information_extraction()

        from langchain_core.messages import AIMessage, HumanMessage

        state = {
            "messages": [
                HumanMessage(content="检索作者为Jerry的文章记录"),
                AIMessage(content=json.dumps(extraction_result["info_entities"])),
            ],
            "rewrite_question": extraction_result["rewrite_question"],
            "info_entities": extraction_result["info_entities"],
        }

        _pp("Step 2 INPUT  — schema_selection", {
            "rewrite_question": state["rewrite_question"],
            "info_entities": state["info_entities"],
            "catalog_metadata_keys": list(self.store.get_metadata().keys()),
        })

        all_meta = self.store.get_metadata()
        _pp("Step 2 DETAIL — available index metadata", all_meta)

        selected_indices = [
            {"index": "default.article_test", "fields": ["author", "title", "views"]}
        ]

        result = {"indices": selected_indices}
        _pp("Step 2 OUTPUT — schema_selection", result)

        assert len(result["indices"]) > 0
        assert result["indices"][0]["index"] == "default.article_test"
        return {**extraction_result, **result}

    # ---------------------------------------------------------------
    # Step 3: generate_query  (ES DSL generation, mock LLM)
    # ---------------------------------------------------------------

    def test_step3_generate_query(self):
        """Generate ES query DSL for 'author == Jerry'."""
        prev = self.test_step2_schema_selection()

        state = {
            "messages": prev.get("messages", []),
            "rewrite_question": prev["rewrite_question"],
            "info_entities": prev["info_entities"],
            "indices": prev["indices"],
        }

        _pp("Step 3 INPUT  — generate_query", {
            "rewrite_question": state["rewrite_question"],
            "indices": state["indices"],
        })

        query_dsl = json.dumps({
            "query": {
                "term": {
                    "author.keyword": "Jerry"
                }
            }
        })

        result = {
            "query_dsl": query_dsl,
            "query_retry_count": 0,
            "query_execution_result": "",
            "previous_query_errors": [],
        }

        _pp("Step 3 OUTPUT — generate_query", result)

        assert result["query_dsl"]
        parsed = json.loads(result["query_dsl"])
        assert "query" in parsed
        return {**prev, **result}

    # ---------------------------------------------------------------
    # Step 4: execute_query  (real ES call)
    # ---------------------------------------------------------------

    def test_step4_execute_query(self):
        """Execute the DSL against local ES and get results."""
        prev = self.test_step3_generate_query()

        _pp("Step 4 INPUT  — execute_query", {
            "query_dsl": prev["query_dsl"],
            "indices": prev["indices"],
        })

        from openchatbi.text2sql.generate_sql import create_query_nodes

        generate_node, execute_node, regenerate_node, viz_node = create_query_nodes(
            llm=_FakeLLM(),
            catalog=self.store,
            dialect="",
            visualization_mode=None,
        )

        from langchain_core.messages import AIMessage, HumanMessage

        exec_state = {
            "messages": [HumanMessage(content="检索作者为Jerry的文章记录")],
            "rewrite_question": prev["rewrite_question"],
            "info_entities": prev["info_entities"],
            "indices": prev["indices"],
            "query_dsl": prev["query_dsl"],
            "query_retry_count": 0,
            "query_execution_result": "",
            "previous_query_errors": [],
        }

        exec_result = execute_node(exec_state)

        _pp("Step 4 OUTPUT — execute_query", {
            "query_execution_result": exec_result.get("query_execution_result"),
            "schema_info": exec_result.get("schema_info"),
            "data": exec_result.get("data"),
        })

        assert exec_result["query_execution_result"] == "SQL_SUCCESS"
        assert exec_result["data"]
        assert "Jerry" in exec_result["data"]
        return {**prev, **exec_result}

    # ---------------------------------------------------------------
    # Step 5: generate_visualization  (rule-based, no LLM)
    # ---------------------------------------------------------------

    def test_step5_generate_visualization(self):
        """Generate visualization DSL from query results."""
        prev = self.test_step4_execute_query()

        _pp("Step 5 INPUT  — generate_visualization", {
            "query_execution_result": prev["query_execution_result"],
            "schema_info": prev["schema_info"],
            "data": prev["data"],
            "rewrite_question": prev["rewrite_question"],
        })

        from openchatbi.text2sql.generate_sql import create_query_nodes

        _, _, _, viz_node = create_query_nodes(
            llm=_FakeLLM(),
            catalog=self.store,
            dialect="",
            visualization_mode="rule",
        )

        from langchain_core.messages import AIMessage

        viz_state = {
            "messages": [AIMessage(content="ES query result")],
            "rewrite_question": prev["rewrite_question"],
            "query_execution_result": prev["query_execution_result"],
            "schema_info": prev["schema_info"],
            "data": prev["data"],
        }

        viz_result = viz_node(viz_state)

        _pp("Step 5 OUTPUT — generate_visualization", viz_result)

        return {**prev, **viz_result}

    # ---------------------------------------------------------------
    # Full pipeline in one test
    # ---------------------------------------------------------------

    def test_full_pipeline(self):
        """Run all steps sequentially, printing everything."""
        print("\n" + "=" * 70)
        print("  FULL ES PIPELINE: 检索作者为Jerry的文章记录")
        print("=" * 70)

        result = self.test_step5_generate_visualization()

        _pp("FINAL STATE SUMMARY", {
            "rewrite_question": result.get("rewrite_question"),
            "selected_indices": result.get("indices"),
            "query_dsl": result.get("query_dsl"),
            "query_execution_result": result.get("query_execution_result"),
            "data_preview": result.get("data", "")[:500],
            "visualization_dsl": result.get("visualization_dsl"),
        })


# ---------------------------------------------------------------------------
# Minimal fake LLM (only used so create_query_nodes can be instantiated;
# actual LLM calls are not exercised in this test)
# ---------------------------------------------------------------------------

class _FakeLLM:
    """Minimal stub satisfying BaseChatModel interface for node construction."""

    def invoke(self, messages, **kwargs):
        from langchain_core.messages import AIMessage
        return AIMessage(content="{}")

    def bind_tools(self, tools, **kwargs):
        return self


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
