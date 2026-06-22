"""Elasticsearch catalog store with file-system persistence.
Metadata is stored as raw ES mappings in a single YAML file, keyed by
``database.index_name``.  No column/table CSV decomposition — the mapping
*is* the schema.
"""
import csv
import logging
import os
import re
from typing import Any
import yaml
from ..catalog_store import CatalogStore
from ..helper import create_engine_instance
from ..registry import register_catalog_store
logger = logging.getLogger(__name__)
@register_catalog_store("elasticsearch")
class ElasticsearchCatalogStore(CatalogStore):
    """Elasticsearch-oriented catalog store.
    Persists index metadata (raw ES mappings), query examples, and
    query-selection examples to local YAML / CSV files.
    """
    def __init__(self, data_path: str, data_warehouse_config: dict):
        if not isinstance(data_path, str) or not data_path.strip():
            raise ValueError("data_path must be a non-empty string")
        if data_warehouse_config is None:
            data_warehouse_config = {}
        self.data_path = data_path.strip()
        self._metadata_file = os.path.join(data_path, "es_metadata.yaml")
        self._query_example_file = os.path.join(data_path, "es_query_example.yaml")
        self._query_selection_file = os.path.join(data_path, "es_query_selection.csv")
        os.makedirs(self.data_path, exist_ok=True)
        self._data_warehouse_config = data_warehouse_config
        self._metadata_cache: dict | None = None
        self._query_example_cache: dict | None = None
        self._query_selection_cache: list[tuple[str, list[str]]] | None = None
        try:
            self._engine = create_engine_instance(data_warehouse_config)
        except Exception as e:
            logger.warning(f"Failed to create ES client: {e}")
            self._engine = None
    # ------------------------------------------------------------------
    # config & engine
    # ------------------------------------------------------------------
    def get_data_warehouse_config(self) -> dict:
        return self._data_warehouse_config
    def get_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError("ES client is not available. Check data warehouse configuration.")
        return self._engine
    # ------------------------------------------------------------------
    # metadata — raw ES mapping per index
    # ------------------------------------------------------------------
    def get_metadata(self, entity: str | None = None, database: str | None = None) -> dict:
        data = self._load_metadata()
        if entity is not None:
            key = entity if "." in entity else f"{database or ''}.{entity}"
            return data.get(key, {})
        if database is not None:
            prefix = f"{database}."
            return {k: v for k, v in data.items() if k.startswith(prefix)}
        return data
    def save_metadata(self, info: dict[str, Any]) -> bool:
        try:
            data = self._load_metadata()
            data.update(info)
            self._save_yaml(self._metadata_file, data)
            self._metadata_cache = data
            return True
        except Exception as e:
            logger.error(f"Failed to save ES metadata: {e}")
            return False
    # ------------------------------------------------------------------
    # query examples
    # ------------------------------------------------------------------
    def get_query_examples(
        self, entity: str | None = None, database: str | None = None
    ) -> list[tuple[str, str, list[str]]]:
        data = self._load_query_examples()
        results: list[tuple[str, str, list[str]]] = []
        for index_key, example_text in data.items():
            if entity is not None:
                expected = entity if "." in entity else f"{database or ''}.{entity}"
                if index_key != expected:
                    continue
            if database is not None and not index_key.startswith(f"{database}."):
                continue
            for q, a in self._parse_qa_text(example_text):
                results.append((q, a, [index_key]))
        return results
    def save_query_examples(
        self, entity: str, examples: list[dict[str, str]], database: str | None = None
    ) -> bool:
        try:
            data = self._load_query_examples()
            key = entity if "." in entity else f"{database or ''}.{entity}"
            text = "\n\n".join(f"Q: {e['question']}\nA: {e['answer']}" for e in examples)
            data[key] = text
            self._save_yaml(self._query_example_file, data)
            self._query_example_cache = data
            return True
        except Exception as e:
            logger.error(f"Failed to save ES query examples: {e}")
            return False
    # ------------------------------------------------------------------
    # query selection examples
    # ------------------------------------------------------------------
    def get_query_selection_examples(self) -> list[tuple[str, list[str]]]:
        if self._query_selection_cache is None:
            self._query_selection_cache = self._load_selection_csv()
        return self._query_selection_cache
    def save_query_selection_examples(self, examples: list[tuple[str, list[str]]]) -> bool:
        try:
            with open(self._query_selection_file, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["question", "selected_indices"])
                writer.writeheader()
                for question, indices in examples:
                    writer.writerow({"question": question, "selected_indices": ",".join(indices)})
            self._query_selection_cache = examples
            return True
        except Exception as e:
            logger.error(f"Failed to save ES query selection examples: {e}")
            return False
    # ------------------------------------------------------------------
    # check_exists
    # ------------------------------------------------------------------
    def check_exists(self) -> bool:
        return os.path.exists(self._metadata_file) and os.path.getsize(self._metadata_file) > 1
    # ------------------------------------------------------------------
    # entity list (override for efficiency)
    # ------------------------------------------------------------------
    def get_entity_list(self, database: str | None = None) -> list[str]:
        return list(self.get_metadata(database=database).keys())
    # ==================================================================
    # internal helpers
    # ==================================================================
    def _load_metadata(self) -> dict:
        if self._metadata_cache is None:
            self._metadata_cache = self._load_yaml(self._metadata_file)
        return self._metadata_cache
    def _load_query_examples(self) -> dict:
        if self._query_example_cache is None:
            self._query_example_cache = self._load_yaml(self._query_example_file)
        return self._query_example_cache
    @staticmethod
    def _load_yaml(path: str) -> dict:
        if not os.path.exists(path):
            return {}
        try:
            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"Failed to load YAML {path}: {e}")
            return {}
    @staticmethod
    def _save_yaml(path: str, data: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    def _load_selection_csv(self) -> list[tuple[str, list[str]]]:
        results: list[tuple[str, list[str]]] = []
        if not os.path.exists(self._query_selection_file):
            return results
        try:
            with open(self._query_selection_file, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    q = row.get("question", "").strip()
                    sel = row.get("selected_indices", "").strip()
                    if q and sel:
                        results.append((q, [s.strip() for s in re.split(r"[, ]+", sel) if s.strip()]))
        except Exception as e:
            logger.warning(f"Failed to load selection CSV: {e}")
        return results
    @staticmethod
    def _parse_qa_text(text: str) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        question = answer = ""
        current = None
        for line in text.strip().splitlines():
            if line.startswith("Q:"):
                if question and answer:
                    pairs.append((question.strip(), answer.strip()))
                question, answer, current = line[2:], "", "Q"
            elif line.startswith("A:"):
                answer, current = line[2:], "A"
            elif current == "Q":
                question += "\n" + line
            elif current == "A":
                answer += "\n" + line
        if question and answer:
            pairs.append((question.strip(), answer.strip()))
        return pairs
