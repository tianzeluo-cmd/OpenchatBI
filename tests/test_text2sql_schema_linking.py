"""Tests for source-aware schema linking functionality."""

from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from openchatbi.graph_state import ESGraphState, SQLGraphState
from openchatbi.text2sql.schema_linking import schema_linking


class TestSchemaLinking:
    @pytest.fixture
    def mock_llm(self):
        llm = Mock()
        llm.invoke.return_value = AIMessage(content='{"tables": [{"table": "default.users", "columns": ["user_id"]}]}')
        return llm

    @pytest.fixture
    def sql_catalog(self):
        catalog = Mock()
        catalog.get_data_warehouse_config.return_value = {"source_type": "sql"}
        catalog.get_metadata.return_value = {
            "default.users": {
                "description": "User profile table",
                "selection_rule": "Use for user-related queries",
                "fields": [
                    {
                        "field_name": "user_id",
                        "display_name": "User ID",
                        "description": "Unique user identifier",
                        "category": "dimension",
                        "type": "bigint",
                    }
                ],
            },
            "default.orders": {
                "description": "Order fact table",
                "fields": [
                    {
                        "field_name": "amount",
                        "display_name": "Amount",
                        "description": "Order amount",
                        "category": "metric",
                        "type": "double",
                    }
                ],
            },
        }
        catalog.get_query_selection_examples.return_value = [("show users", ["default.users"])]
        return catalog

    @pytest.fixture
    def es_catalog(self):
        catalog = Mock()
        catalog.get_data_warehouse_config.return_value = {"source_type": "elasticsearch"}
        catalog.get_metadata.return_value = {
            "default.article_test": {
                "description": "Article index",
                "query_rule": "Use for article searches",
                "mapping": {
                    "properties": {
                        "author": {"type": "keyword"},
                        "title": {"type": "text"},
                    }
                },
            }
        }
        catalog.get_query_selection_examples.return_value = [("find articles by author", ["default.article_test"])]
        return catalog

    def test_sql_schema_linking_returns_tables(self, mock_llm, sql_catalog):
        state = SQLGraphState(
            messages=[HumanMessage(content="show users")],
            rewrite_question="show users",
            info_entities={"keywords": ["users"], "dimensions": ["user_id"], "metrics": []},
        )

        with patch("openchatbi.text2sql.schema_linking.extract_json_from_answer") as mock_extract:
            mock_extract.return_value = {"tables": [{"table": "default.users", "columns": ["user_id"]}]}
            result = schema_linking(mock_llm, sql_catalog)(state)

        assert result["tables"][0]["table"] == "default.users"

    def test_schema_linking_populates_query_state_bucket(self, mock_llm, sql_catalog):
        state = SQLGraphState(
            messages=[HumanMessage(content="show users")],
            active_source_type="sql",
            query_states={"sql": {"messages": [HumanMessage(content="show users")]}},
            rewrite_question="show users",
            info_entities={"keywords": ["users"], "dimensions": ["user_id"], "metrics": []},
        )

        with patch("openchatbi.text2sql.schema_linking.extract_json_from_answer") as mock_extract:
            mock_extract.return_value = {"tables": [{"table": "default.users", "columns": ["user_id"]}]}
            result = schema_linking(mock_llm, sql_catalog)(state)

        assert result["query_states"]["sql"]["tables"][0]["table"] == "default.users"
        assert result["tables"][0]["table"] == "default.users"

    def test_schema_linking_missing_rewrite_question(self, mock_llm, sql_catalog):
        result = schema_linking(mock_llm, sql_catalog)(SQLGraphState(messages=[]))
        assert result == {}

    def test_schema_linking_retries_invalid_selection(self, mock_llm, sql_catalog):
        state = SQLGraphState(
            messages=[HumanMessage(content="show users")],
            rewrite_question="show users",
            info_entities={"keywords": ["users"], "dimensions": ["user_id"], "metrics": []},
        )

        with patch("openchatbi.text2sql.schema_linking.extract_json_from_answer") as mock_extract:
            mock_extract.side_effect = [
                {"tables": [{"table": "default.unknown"}]},
                {"tables": [{"table": "default.users", "columns": ["user_id"]}]},
            ]
            result = schema_linking(mock_llm, sql_catalog)(state)

        assert result["tables"][0]["table"] == "default.users"

    def test_es_schema_linking_returns_indices(self, es_catalog):
        llm = Mock()
        llm.invoke.return_value = AIMessage(
            content='{"indices": [{"index": "default.article_test", "columns": ["author", "title"]}]}'
        )
        state = ESGraphState(
            messages=[HumanMessage(content="find articles by author")],
            rewrite_question="find articles by author",
            info_entities={"keywords": ["article", "author"], "dimensions": ["author"], "metrics": []},
        )

        with patch("openchatbi.text2sql.schema_linking.extract_json_from_answer") as mock_extract:
            mock_extract.return_value = {
                "indices": [{"index": "default.article_test", "columns": ["author", "title"]}]
            }
            result = schema_linking(llm, es_catalog)(state)

        assert result["indices"][0]["index"] == "default.article_test"
