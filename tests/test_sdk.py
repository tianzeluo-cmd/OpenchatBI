"""Tests for the embeddable SDK wrapper."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from openchatbi.catalog import CatalogStore
from openchatbi.config_loader import ConfigLoader
from openchatbi.runtime import get_runtime_config, get_runtime_sop_docs_dir
from openchatbi.sdk import OpenChatBILLMConfig, OpenChatBISDK


class FakeGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, payload, config=None, **kwargs):
        self.calls.append((payload, config, kwargs))
        runtime_config = get_runtime_config()
        runtime_sop_dir = get_runtime_sop_docs_dir()
        return {
            "payload": payload,
            "config": config,
            "runtime_organization": runtime_config.organization if runtime_config else None,
            "runtime_sop_dir": str(runtime_sop_dir) if runtime_sop_dir else None,
        }


class TestOpenChatBISDK:
    def test_config_loader_resolve_accepts_prebuilt_catalog_store(self):
        catalog_store = MagicMock(spec=CatalogStore)
        catalog_store.get_data_warehouse_config.return_value = {"source_type": "sql", "uri": "sqlite:///:memory:"}
        llm = MagicMock()

        resolved = ConfigLoader().resolve(
            {
                "default_llm": llm,
                "catalog_store": catalog_store,
                "data_warehouse_config": {"source_type": "sql", "uri": "sqlite:///:memory:"},
            }
        )

        assert resolved.catalog_store is catalog_store
        assert resolved.catalog_stores["default"] is catalog_store
        assert resolved.default_catalog_store == "default"

    def test_sdk_invoke_uses_runtime_config_and_sop_path(self, tmp_path):
        catalog_store = MagicMock(spec=CatalogStore)
        catalog_store.get_data_warehouse_config.return_value = {"source_type": "sql", "uri": "sqlite:///:memory:"}
        default_llm = MagicMock()
        sop_docs_path = tmp_path / "sop_docs"
        sop_docs_path.mkdir()
        fake_graph = FakeGraph()

        sdk = OpenChatBISDK(
            catalog_store=catalog_store,
            llm=OpenChatBILLMConfig(default_llm=default_llm),
            sop_docs_path=sop_docs_path,
            organization="SDK Org",
        )

        with patch("openchatbi.sdk.build_agent_graph_sync", return_value=fake_graph) as mock_build_graph:
            result = sdk.invoke("帮我排查订单异常", thread_id="thread-1", user_id="user-1")

        mock_build_graph.assert_called_once()
        assert result["payload"] == {"messages": [("user", "帮我排查订单异常")]}
        assert result["config"]["configurable"] == {"thread_id": "thread-1", "user_id": "user-1"}
        assert result["runtime_organization"] == "SDK Org"
        assert Path(result["runtime_sop_dir"]) == sop_docs_path.resolve()

    def test_sdk_reuses_cached_sync_graph(self):
        catalog_store = MagicMock(spec=CatalogStore)
        catalog_store.get_data_warehouse_config.return_value = {"source_type": "sql", "uri": "sqlite:///:memory:"}
        sdk = OpenChatBISDK(
            catalog_store=catalog_store,
            llm=OpenChatBILLMConfig(default_llm=MagicMock()),
        )
        fake_graph = FakeGraph()

        with patch("openchatbi.sdk.build_agent_graph_sync", return_value=fake_graph) as mock_build_graph:
            graph1 = sdk.get_graph()
            graph2 = sdk.get_graph()

        assert graph1 is graph2
        mock_build_graph.assert_called_once()
