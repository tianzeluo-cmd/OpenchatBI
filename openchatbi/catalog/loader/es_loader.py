"""Elasticsearch data catalog loader.

Reads index mappings from ES and persists them via CatalogStore.
Metadata for each index is simply its raw mapping dict.
"""

import logging
from collections.abc import Mapping
from typing import Any

from elasticsearch import Elasticsearch

from openchatbi.catalog.catalog_store import CatalogStore

logger = logging.getLogger(__name__)


class EsDataCatalogLoader:
    """Load data catalog from Elasticsearch indices."""

    def __init__(self, client: Elasticsearch, include_indices: list[str] | None = None):
        self.client = client
        self.include_indices = include_indices

    def get_index_mappings(self) -> dict[str, dict[str, Any]]:
        """Return ``{index_name: mapping_dict}`` for every target index."""
        try:
            if self.include_indices:
                index_names = [
                    idx for idx in self.include_indices
                    if self.client.indices.exists(index=idx)
                ]
            else:
                entries = self.client.cat.indices(format="json", h="index")
                index_names = [
                    e["index"] for e in entries if not e["index"].startswith(".")
                ]

            logger.info(f"Found {len(index_names)} ES indices to process")

            result: dict[str, dict[str, Any]] = {}
            for name in index_names:
                try:
                    resp = self.client.indices.get_mapping(index=name)
                    result[name] = self._to_builtin(resp[name].get("mappings", {}))
                    logger.debug(f"Got mapping for index {name}")
                except Exception as e:
                    logger.error(f"Failed to get mapping for index {name}: {e}")
            return result

        except Exception as e:
            logger.error(f"Failed to list ES indices: {e}")
            return {}

    def save_to_catalog_store(
        self, catalog_store: CatalogStore, database_name: str | None = None
    ) -> bool:
        """Fetch mappings from ES and persist via *catalog_store*."""
        if database_name is None:
            database_name = "default"

        try:
            mappings = self.get_index_mappings()
            if not mappings:
                logger.warning(
                    "No Elasticsearch mappings were loaded. include_indices=%s",
                    self.include_indices,
                )
                return False

            success_count = 0
            for index_name, mapping in mappings.items():
                try:
                    entity_key = f"{database_name}.{index_name}" if database_name else index_name
                    description = mapping.get("_meta", {}).get("description", "")
                    metadata = {
                        entity_key: {
                            "description": description,
                            "selection_rule": "",
                            "query_rule": "",
                            "mapping": mapping,
                        }
                    }
                    if catalog_store.save_metadata(metadata):
                        success_count += 1
                        logger.info(f"Loaded entity: {entity_key}")
                    else:
                        logger.error("Failed to save metadata for entity: %s", entity_key)

                    catalog_store.save_query_examples(
                        index_name,
                        [{"question": "null", "answer": "null"}],
                        database_name,
                    )
                except Exception as e:
                    logger.error(f"Error loading index {index_name}: {e}")

            catalog_store.save_query_selection_examples([("", [])])
            logger.info(f"Load completed: {success_count}/{len(mappings)} entities loaded")
            return success_count == len(mappings)

        except Exception as e:
            logger.error(f"Failed to load ES data to catalog store: {e}")
            return False

    @staticmethod
    def _to_builtin(value: Any) -> Any:
        """Convert client response objects into plain Python containers."""
        if isinstance(value, Mapping):
            return {str(k): EsDataCatalogLoader._to_builtin(v) for k, v in value.items()}
        if isinstance(value, list):
            return [EsDataCatalogLoader._to_builtin(v) for v in value]
        if isinstance(value, tuple):
            return [EsDataCatalogLoader._to_builtin(v) for v in value]
        return value
