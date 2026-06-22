"""High-level SDK wrapper for embedding OpenChatBI into other projects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from openchatbi.agent_graph import build_agent_graph_async, build_agent_graph_sync
from openchatbi.catalog import CatalogStore
from openchatbi.config_loader import Config, ConfigLoader
from openchatbi.observability import enrich_run_config
from openchatbi.runtime import runtime_session


class OpenChatBILLMConfig(BaseModel):
    """LLM objects to inject into the SDK."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    default_llm: Any
    embedding_model: Any | None = None
    text2sql_llm: Any | None = None
    llm_provider: str | None = None
    llm_providers: dict[str, Any] = Field(default_factory=dict)


class OpenChatBISDK:
    """Embeddable OpenChatBI SDK with injected catalog, models, and SOP docs."""

    def __init__(
        self,
        *,
        catalog_store: CatalogStore,
        llm: OpenChatBILLMConfig,
        sop_docs_path: str | Path | None = None,
        organization: str = "The Company",
        dialect: str = "presto",
        bi_config: dict[str, Any] | None = None,
        data_warehouse_config: dict[str, Any] | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        report_directory: str = "./data",
        python_executor: str = "local",
        visualization_mode: str | None = "rule",
        context_config: dict[str, Any] | None = None,
        timeseries_forecasting_service_url: str = "http://localhost:8765",
        config: dict[str, Any] | Config | None = None,
    ) -> None:
        if config is None:
            resolved_data_warehouse_config = data_warehouse_config or catalog_store.get_data_warehouse_config()
            config = {
                "organization": organization,
                "dialect": dialect,
                "default_llm": llm.default_llm,
                "embedding_model": llm.embedding_model,
                "text2sql_llm": llm.text2sql_llm,
                "llm_provider": llm.llm_provider,
                "llm_providers": llm.llm_providers,
                "bi_config": bi_config or {},
                "data_warehouse_config": resolved_data_warehouse_config,
                "catalog_store": catalog_store,
                "catalog_stores": {"default": catalog_store},
                "default_catalog_store": "default",
                "mcp_servers": mcp_servers or [],
                "report_directory": report_directory,
                "python_executor": python_executor,
                "visualization_mode": visualization_mode,
                "context_config": context_config or {},
                "timeseries_forecasting_service_url": timeseries_forecasting_service_url,
            }

        self._loader = ConfigLoader()
        self.config = self._loader.resolve(config)
        self.catalog_store = self.config.catalog_store
        self.sop_docs_path = Path(sop_docs_path).expanduser().resolve() if sop_docs_path is not None else None
        self._sync_graphs: dict[str, CompiledStateGraph] = {}
        self._async_graphs: dict[str, CompiledStateGraph] = {}

    def _provider_key(self, provider: str | None) -> str:
        return provider or "__default__"

    def _normalize_input(self, input_data: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(input_data, str):
            return {"messages": [("user", input_data)]}
        return input_data

    def _normalize_run_config(
        self,
        *,
        provider: str | None = None,
        thread_id: str = "default",
        user_id: str = "default",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return enrich_run_config(
            config,
            config=self.config,
            user_id=user_id,
            thread_id=thread_id,
            provider=provider,
        )

    def get_graph(
        self,
        *,
        provider: str | None = None,
        checkpointer: Any = None,
        memory_store: Any = None,
        enable_context_management: bool = True,
    ) -> CompiledStateGraph:
        """Build or return a cached sync graph."""
        key = self._provider_key(provider)
        if key in self._sync_graphs:
            return self._sync_graphs[key]

        with runtime_session(self.config, self.sop_docs_path):
            graph = build_agent_graph_sync(
                self.catalog_store,
                checkpointer=checkpointer,
                memory_store=memory_store,
                enable_context_management=enable_context_management,
                llm_provider=provider,
            )
        self._sync_graphs[key] = graph
        return graph

    async def get_async_graph(
        self,
        *,
        provider: str | None = None,
        checkpointer: Any = None,
        memory_store: Any = None,
        memory_tools: list[Any] | None = None,
        enable_context_management: bool = True,
    ) -> CompiledStateGraph:
        """Build or return a cached async graph."""
        key = self._provider_key(provider)
        if key in self._async_graphs:
            return self._async_graphs[key]

        with runtime_session(self.config, self.sop_docs_path):
            graph = await build_agent_graph_async(
                self.catalog_store,
                checkpointer=checkpointer,
                memory_store=memory_store,
                memory_tools=memory_tools,
                enable_context_management=enable_context_management,
                llm_provider=provider,
            )
        self._async_graphs[key] = graph
        return graph

    def invoke(
        self,
        input_data: str | dict[str, Any],
        *,
        provider: str | None = None,
        thread_id: str = "default",
        user_id: str = "default",
        run_config: dict[str, Any] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Invoke the sync graph."""
        graph = self.get_graph(provider=provider)
        with runtime_session(self.config, self.sop_docs_path):
            return graph.invoke(
                self._normalize_input(input_data),
                config=self._normalize_run_config(
                    provider=provider,
                    thread_id=thread_id,
                    user_id=user_id,
                    config=run_config,
                ),
                **kwargs,
            )

    async def ainvoke(
        self,
        input_data: str | dict[str, Any],
        *,
        provider: str | None = None,
        thread_id: str = "default",
        user_id: str = "default",
        run_config: dict[str, Any] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Invoke the async graph."""
        graph = await self.get_async_graph(provider=provider)
        with runtime_session(self.config, self.sop_docs_path):
            return await graph.ainvoke(
                self._normalize_input(input_data),
                config=self._normalize_run_config(
                    provider=provider,
                    thread_id=thread_id,
                    user_id=user_id,
                    config=run_config,
                ),
                **kwargs,
            )

    def stream(
        self,
        input_data: str | dict[str, Any],
        *,
        provider: str | None = None,
        thread_id: str = "default",
        user_id: str = "default",
        run_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Stream sync graph events."""
        graph = self.get_graph(provider=provider)
        with runtime_session(self.config, self.sop_docs_path):
            yield from graph.stream(
                self._normalize_input(input_data),
                config=self._normalize_run_config(
                    provider=provider,
                    thread_id=thread_id,
                    user_id=user_id,
                    config=run_config,
                ),
                **kwargs,
            )

    async def astream(
        self,
        input_data: str | dict[str, Any],
        *,
        provider: str | None = None,
        thread_id: str = "default",
        user_id: str = "default",
        run_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Stream async graph events."""
        graph = await self.get_async_graph(provider=provider)
        with runtime_session(self.config, self.sop_docs_path):
            async for item in graph.astream(
                self._normalize_input(input_data),
                config=self._normalize_run_config(
                    provider=provider,
                    thread_id=thread_id,
                    user_id=user_id,
                    config=run_config,
                ),
                **kwargs,
            ):
                yield item


def create_sdk(
    *,
    catalog_store: CatalogStore,
    llm: OpenChatBILLMConfig,
    sop_docs_path: str | Path | None = None,
    **kwargs,
) -> OpenChatBISDK:
    """Convenience factory for the embeddable SDK."""
    return OpenChatBISDK(catalog_store=catalog_store, llm=llm, sop_docs_path=sop_docs_path, **kwargs)
