"""MySQL catalog store implementation with file-system persistence."""

import csv
import logging
import os
import re
import traceback
from typing import Any

import yaml

from ..catalog_store import CatalogStore, split_db_table_name
from ..helper import create_engine_instance
from ..registry import register_catalog_store

logger = logging.getLogger(__name__)


@register_catalog_store("mysql")
class MysqlCatalogStore(CatalogStore):
    """MySQL-oriented catalog store with file-system persistence.

    Stores catalog data in CSV and YAML files on the local filesystem.
    """

    data_path: str
    table_info_file: str
    query_example_file: str
    query_selection_example_file: str
    table_columns_file: str
    common_columns_file: str
    table_spec_columns_file: str

    _table_info_cache: dict | None
    _table_columns_cache: dict | None
    _common_columns_cache: dict | None
    _table_spec_columns_cache: dict | None
    _query_example_cache: dict | None
    _query_selection_example_cache: dict | None

    _data_warehouse_config: dict
    _engine: Any

    def __init__(self, data_path: str, data_warehouse_config: dict):
        if not isinstance(data_path, str) or not data_path.strip():
            raise ValueError("data_path must be a non-empty string")

        if data_warehouse_config is None:
            data_warehouse_config = {}
        elif not isinstance(data_warehouse_config, dict):
            raise ValueError("data_warehouse_config must be a dictionary")

        self.data_path = data_path.strip()
        self.table_info_file = os.path.join(data_path, "table_info.yaml")
        self.query_example_file = os.path.join(data_path, "sql_example.yaml")
        self.query_selection_example_file = os.path.join(data_path, "table_selection_example.csv")
        self.table_columns_file = os.path.join(data_path, "table_columns.csv")
        self.common_columns_file = os.path.join(data_path, "common_columns.csv")
        self.table_spec_columns_file = os.path.join(data_path, "table_spec_columns.csv")

        try:
            os.makedirs(self.data_path, exist_ok=True)
        except (OSError, PermissionError) as e:
            raise RuntimeError(f"Failed to create data directory '{self.data_path}': {e}") from e

        self._table_info_cache = None
        self._table_columns_cache = None
        self._common_columns_cache = None
        self._table_spec_columns_cache = None
        self._query_example_cache = None
        self._query_selection_example_cache = None

        self._data_warehouse_config = data_warehouse_config
        try:
            self._engine = create_engine_instance(data_warehouse_config)
        except (ImportError, ValueError, OSError) as e:
            logger.warning(f"Failed to create engine: {e}. Some catalog operations may not work.")
            self._engine = None

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def _clear_cache(self) -> None:
        self._table_info_cache = None
        self._table_columns_cache = None
        self._common_columns_cache = None
        self._table_spec_columns_cache = None
        self._query_example_cache = None
        self._query_selection_example_cache = None
        logger.debug("Cleared all caches")

    # ------------------------------------------------------------------
    # CatalogStore interface — config & engine
    # ------------------------------------------------------------------

    def get_data_warehouse_config(self) -> dict:
        return self._data_warehouse_config

    def get_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError("Engine is not available. Check data warehouse configuration.")
        return self._engine

    # ------------------------------------------------------------------
    # CatalogStore interface — metadata
    # ------------------------------------------------------------------

    def get_metadata(self, entity: str | None = None, database: str | None = None) -> dict:
        if entity is not None:
            return self._get_single_entity_metadata(entity, database)
        return self._get_all_entity_metadata(database)

    def _get_all_entity_metadata(self, database: str | None = None) -> dict:
        tables_schema = self._get_all_table_schema()
        common_cols = self._get_common_columns()
        spec_cols = self._get_table_spec_columns()
        table_info_data = self._get_table_info_data()

        result: dict[str, dict] = {}
        for full_table_name, column_names in tables_schema.items():
            _, db_name, table_name = split_db_table_name(full_table_name)
            if database is not None and db_name != database:
                continue
            fields = self._build_fields_list(full_table_name, column_names, common_cols, spec_cols)
            info = self._extract_table_info(table_info_data, db_name, table_name)
            info["fields"] = fields
            result[full_table_name] = info
        return result

    def _get_single_entity_metadata(self, entity: str, database: str | None = None) -> dict:
        full_table_name, db_name, table_name = split_db_table_name(entity, database)

        tables_schema = self._get_all_table_schema()
        if full_table_name not in tables_schema:
            return {}

        column_names = tables_schema[full_table_name]
        common_cols = self._get_common_columns()
        spec_cols = self._get_table_spec_columns()
        table_info_data = self._get_table_info_data()

        info = self._extract_table_info(table_info_data, db_name, table_name)
        info["fields"] = self._build_fields_list(full_table_name, column_names, common_cols, spec_cols)
        return info

    @staticmethod
    def _extract_table_info(table_info_data: dict, db_name: str, table_name: str) -> dict:
        if db_name in table_info_data and table_name in table_info_data[db_name]:
            return table_info_data[db_name][table_name].copy()
        return {}

    @staticmethod
    def _build_fields_list(
        full_table_name: str,
        column_names: list[str],
        common_cols: dict[str, dict],
        spec_cols: dict[str, dict],
    ) -> list[dict[str, Any]]:
        fields: list[dict[str, Any]] = []
        for col_name in column_names:
            key = f"{full_table_name}:{col_name}"
            if key in spec_cols:
                col_info = spec_cols[key].copy()
                col_info["is_common"] = False
                if "column_name" in col_info and "field_name" not in col_info:
                    col_info["field_name"] = col_info["column_name"]
                fields.append(col_info)
            elif col_name in common_cols:
                col_info = common_cols[col_name].copy()
                col_info["is_common"] = True
                if "column_name" in col_info and "field_name" not in col_info:
                    col_info["field_name"] = col_info["column_name"]
                fields.append(col_info)
        return fields

    def save_metadata(self, info: dict[str, Any]) -> bool:
        try:
            table_info = self._load_yaml_file(self.table_info_file)
            all_ok = True

            for entity_name, entity_data in info.items():
                self._validate_entity_name(entity_name)

                fields = entity_data.get("fields", [])
                entity_level_info = {k: v for k, v in entity_data.items() if k != "fields"}

                self._validate_entity_info(entity_level_info)
                if fields:
                    self._validate_field_data(fields)

                full_table_name, db_name, table_name = split_db_table_name(entity_name)

                if fields and not self._save_columns(table_name, fields, db_name):
                    logger.error(f"Failed to save fields for entity {full_table_name}")
                    all_ok = False
                    continue

                if db_name not in table_info:
                    table_info[db_name] = {}
                table_info[db_name][table_name] = entity_level_info

            success = self._save_yaml_file(self.table_info_file, table_info)
            if success:
                logger.info(f"Successfully saved metadata for {list(info.keys())}")
                self._clear_cache()

            return success and all_ok
        except Exception as e:
            logger.error(f"Unexpected error when saving metadata: {e}")
            logger.error(traceback.format_stack())
            return False

    # ------------------------------------------------------------------
    # CatalogStore interface — query examples
    # ------------------------------------------------------------------

    def get_query_examples(
        self, entity: str | None = None, database: str | None = None
    ) -> list[tuple[str, str, list[str]]]:
        if self._query_example_cache is None:
            self._query_example_cache = self._load_yaml_file(self.query_example_file)

        if entity is None:
            examples: list[tuple[str, str, list[str]]] = []
            for db_name, tables in self._query_example_cache.items():
                for table_name, example_text in tables.items():
                    qa_pairs = self._parse_example_text(example_text)
                    examples.extend([(q, a, [f"{db_name}.{table_name}"]) for q, a in qa_pairs])
            return examples

        full_table_name, db_name, table_name = split_db_table_name(entity, database)
        examples = []
        if db_name in self._query_example_cache:
            if table_name in self._query_example_cache[db_name]:
                qa_pairs = self._parse_example_text(self._query_example_cache[db_name][table_name])
                examples.extend([(q, a, [full_table_name]) for q, a in qa_pairs])
        return examples

    def save_query_examples(
        self, entity: str, examples: list[dict[str, str]], database: str | None = None
    ) -> bool:
        self._validate_entity_name(entity)
        self._validate_query_examples(examples)

        try:
            full_table_name, db_name, table_name = split_db_table_name(entity, database)
            query_examples = self._load_yaml_file(self.query_example_file)

            if db_name not in query_examples:
                query_examples[db_name] = {}

            example_text = ""
            for example in examples:
                example_text += f"Q: {example['question']}\nA: {example['answer']}\n\n"
            query_examples[db_name][table_name] = example_text.strip()

            success = self._save_yaml_file(self.query_example_file, query_examples)
            if success:
                logger.info(f"Successfully saved {len(examples)} query examples for {full_table_name}")
                self._query_example_cache = query_examples
            return success
        except Exception as e:
            logger.error(f"Unexpected error when saving query examples: {e}")
            logger.error(traceback.format_stack())
            return False

    # ------------------------------------------------------------------
    # CatalogStore interface — query selection examples
    # ------------------------------------------------------------------

    def get_query_selection_examples(self) -> list[tuple[str, list[str]]]:
        if self._query_selection_example_cache is None:
            self._query_selection_example_cache = self._load_selection_examples_from_csv(
                self.query_selection_example_file
            )
        return self._query_selection_example_cache

    def save_query_selection_examples(self, examples: list[tuple[str, list[str]]]) -> bool:
        example_data = []
        for example in examples:
            example_data.append({"question": example[0], "selected_tables": example[1]})
        save_success = self._save_csv_file(
            self.query_selection_example_file, example_data, ["question", "selected_tables"]
        )
        if save_success:
            logger.info(f"Successfully saved {len(examples)} query selection examples.")
        return save_success

    # ------------------------------------------------------------------
    # CatalogStore interface — check_exists
    # ------------------------------------------------------------------

    def check_exists(self) -> bool:
        try:
            files_missing = (
                not os.path.exists(self.table_columns_file)
                or not os.path.exists(self.common_columns_file)
                or os.path.getsize(self.table_columns_file) <= 1
                or os.path.getsize(self.common_columns_file) <= 1
            )
            return not files_missing
        except Exception as e:
            logger.warning(f"Error checking catalog existence: {e}")
            logger.error(traceback.format_stack())
            return False

    # ------------------------------------------------------------------
    # Efficient override of get_entity_list
    # ------------------------------------------------------------------

    def get_entity_list(self, database: str | None = None) -> list[str]:
        tables = self._get_all_table_schema()
        if database is None:
            return list(tables.keys())
        filtered = []
        for full_table_name in tables:
            _, db_name, _ = split_db_table_name(full_table_name)
            if db_name == database:
                filtered.append(full_table_name)
        return filtered

    # ==================================================================
    # Internal helpers
    # ==================================================================

    # --- validation ---------------------------------------------------

    @staticmethod
    def _validate_entity_name(name: str) -> bool:
        if not name or not isinstance(name, str):
            raise ValueError("Entity name must be a non-empty string")
        invalid_chars = ["/", "\\", "*", "?", "<", ">", "|", '"', "'"]
        if any(c in name for c in invalid_chars):
            raise ValueError(f"Entity name contains invalid characters: {name}")
        return True

    @staticmethod
    def _validate_field_data(fields: list[dict[str, Any]]) -> bool:
        if not isinstance(fields, list):
            raise ValueError("Fields must be a list")
        required = {"column_name", "type"}
        for i, field in enumerate(fields):
            if not isinstance(field, dict):
                raise ValueError(f"Field {i} must be a dictionary")
            missing = required - set(field.keys())
            if missing:
                raise ValueError(f"Field {i} missing required keys: {missing}")
            if not isinstance(field.get("column_name"), str) or not field["column_name"].strip():
                raise ValueError(f"Field {i}: column_name must be a non-empty string")
            if not isinstance(field.get("type"), str) or not field["type"].strip():
                raise ValueError(f"Field {i}: type must be a non-empty string")
        return True

    @staticmethod
    def _validate_entity_info(info: dict[str, Any]) -> bool:
        if not isinstance(info, dict):
            raise ValueError("Entity information must be a dictionary")
        for key in ("description", "selection_rule"):
            if key in info:
                val = info[key]
                if val is not None and not isinstance(val, str):
                    raise ValueError(f"Entity information field '{key}' must be a string or None")
        return True

    @staticmethod
    def _validate_query_examples(examples: list[dict[str, str]]) -> bool:
        if not isinstance(examples, list):
            raise ValueError("Examples must be a list")
        required = {"question", "answer"}
        for i, ex in enumerate(examples):
            if not isinstance(ex, dict):
                raise ValueError(f"Example {i} must be a dictionary")
            missing = required - set(ex.keys())
            if missing:
                raise ValueError(f"Example {i} missing required fields: {missing}")
            for field in required:
                val = ex.get(field)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Example {i}: {field} must be a non-empty string")
        return True

    # --- file I/O -----------------------------------------------------

    @staticmethod
    def _load_yaml_file(file_path: str) -> dict:
        if not os.path.exists(file_path):
            logger.debug(f"YAML file does not exist: {file_path}")
            return {}
        try:
            with open(file_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                logger.debug(f"Successfully loaded YAML file: {file_path}")
                return data
        except Exception as e:
            logger.error(f"Failed to load YAML file {file_path}: {e}")
            logger.error(traceback.format_stack())
            return {}

    @staticmethod
    def _load_csv_file(file_path: str) -> list[dict[str, str]]:
        if not os.path.exists(file_path):
            logger.debug(f"CSV file does not exist: {file_path}")
            return []
        try:
            result = []
            with open(file_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    result.append(row)
            logger.debug(f"Successfully loaded CSV file: {file_path} with {len(result)} rows")
            return result
        except Exception as e:
            logger.error(f"Failed to load CSV file {file_path}: {e}")
            logger.error(traceback.format_stack())
            return []

    @staticmethod
    def _save_yaml_file(file_path: str, data: dict) -> bool:
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            return True
        except Exception as e:
            logger.error(f"Failed to save YAML file {file_path}: {e}")
            logger.error(traceback.format_stack())
            return False

    @staticmethod
    def _save_csv_file(file_path: str, data: list[dict[str, str]], headers: list[str] = None) -> bool:
        try:
            if not data:
                return True
            all_headers = set()
            for row in data:
                all_headers.update(row.keys())
            if headers is not None:
                for key in all_headers:
                    if key not in headers:
                        headers.append(key)
            with open(file_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                for row in data:
                    writer.writerow(row)
            return True
        except Exception as e:
            logger.error(f"Failed to save CSV file {file_path}: {e}")
            logger.error(traceback.format_stack())
            return False

    # --- data loading helpers -----------------------------------------

    def _load_tables(self) -> dict[str, list[str]]:
        table_columns_csv = self._load_csv_file(self.table_columns_file)
        table_dict: dict[str, list[str]] = {}
        for row in table_columns_csv:
            if "db_name" in row and "table_name" in row and "column_name" in row:
                full_table_name = f"{row['db_name']}.{row['table_name']}"
                if full_table_name not in table_dict:
                    table_dict[full_table_name] = []
                table_dict[full_table_name].append(row["column_name"])
        return table_dict

    def _load_common_columns(self) -> dict[str, dict[str, Any]]:
        columns_csv = self._load_csv_file(self.common_columns_file)
        column_dict: dict[str, dict[str, Any]] = {}
        for row in columns_csv:
            if row.get("column_name") and row.get("type"):
                column_info = {k: v for k, v in row.items() if k != ""}
                column_dict[row["column_name"]] = column_info
        return column_dict

    def _load_table_spec_columns(self) -> dict[str, dict[str, Any]]:
        columns_csv = self._load_csv_file(self.table_spec_columns_file)
        column_dict: dict[str, dict[str, Any]] = {}
        for row in columns_csv:
            if "db_name" in row and "table_name" in row and "column_name" in row and row["column_name"]:
                full_table_name = f"{row['db_name']}.{row['table_name']}"
                column_info = {k: v for k, v in row.items() if k != ""}
                column_dict[f"{full_table_name}:{row['column_name']}"] = column_info
        return column_dict

    @staticmethod
    def _load_selection_examples_from_csv(file_path: str) -> list[tuple[str, list[str]]]:
        examples: list[tuple[str, list[str]]] = []
        try:
            with open(file_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    question = row.get("question", "").strip()
                    selected = row.get("selected_tables", "").strip()
                    if question and selected:
                        entity_list = [p.strip() for p in re.split(r"[ ,\n]", selected) if p.strip()]
                        examples.append((question, entity_list))
        except (FileNotFoundError, PermissionError, UnicodeDecodeError) as e:
            logger.warning(f"Failed to load query selection examples from {file_path}: {e}")
        return examples

    def _parse_example_text(self, example_text: str) -> list[tuple[str, str]]:
        examples: list[tuple[str, str]] = []
        lines = example_text.strip().split("\n")
        question = ""
        answer = ""
        current_type = None

        for line in lines:
            if line.startswith("Q:"):
                if question and answer:
                    examples.append((question.strip(), answer.strip()))
                    question = ""
                    answer = ""
                question = line[2:]
                current_type = "Q"
            elif line.startswith("A:"):
                answer = line[2:]
                current_type = "A"
            else:
                if current_type == "Q":
                    question += "\n" + line
                elif current_type == "A":
                    answer += "\n" + line

        if question and answer:
            examples.append((question.strip(), answer.strip()))
        return examples

    # --- cached accessors ---------------------------------------------

    def _get_all_table_schema(self) -> dict[str, list[str]]:
        if self._table_columns_cache is None:
            self._table_columns_cache = self._load_tables()
        return {k: v.copy() for k, v in self._table_columns_cache.items()}

    def _get_common_columns(self) -> dict[str, dict[str, Any]]:
        if self._common_columns_cache is None:
            self._common_columns_cache = self._load_common_columns()
        return {k: v.copy() for k, v in self._common_columns_cache.items()}

    def _get_table_spec_columns(self) -> dict[str, dict[str, Any]]:
        if self._table_spec_columns_cache is None:
            self._table_spec_columns_cache = self._load_table_spec_columns()
        return {k: v.copy() for k, v in self._table_spec_columns_cache.items()}

    def _get_table_info_data(self) -> dict:
        if self._table_info_cache is None:
            self._table_info_cache = self._load_yaml_file(self.table_info_file)
        return self._table_info_cache

    # --- column persistence -------------------------------------------

    def _save_columns(self, table_name: str, columns: list[dict[str, Any]], db_name: str = "") -> bool:
        full_table_name, db_name, table_name = split_db_table_name(table_name, db_name)
        tables_data = self._load_csv_file(self.table_columns_file)
        common_columns_dict = self._load_common_columns()
        table_spec_columns_dict = self._load_table_spec_columns()

        existing_table_columns: set[str] = set()
        for row in tables_data:
            if "db_name" in row and "table_name" in row and "column_name" in row:
                key = f"{row['db_name']}.{row['table_name']}:{row['column_name']}"
                existing_table_columns.add(key)

        for column in columns:
            if "column_name" not in column:
                continue

            column_name = column["column_name"]
            is_common_column = column.get("is_common", False)

            key = f"{full_table_name}:{column_name}"
            column_info = {k: str(v) for k, v in column.items() if k != "is_common"}
            if not is_common_column:
                column_info["db_name"] = db_name
                column_info["table_name"] = table_name

            if key not in existing_table_columns:
                tables_data.append({"db_name": db_name, "table_name": table_name, "column_name": column_name})
                existing_table_columns.add(key)
                if is_common_column:
                    if column_name not in common_columns_dict:
                        logger.info(f"Add new column {column_name}")
                        common_columns_dict[column_name] = column_info
                else:
                    table_spec_columns_dict[key] = column_info

        tables_ok = self._save_csv_file(
            self.table_columns_file, tables_data, ["db_name", "table_name", "column_name"]
        )
        common_ok = self._save_csv_file(
            self.common_columns_file,
            list(common_columns_dict.values()),
            ["column_name", "display_name", "alias", "type", "category", "tag", "description"],
        )
        spec_ok = self._save_csv_file(
            self.table_spec_columns_file,
            list(table_spec_columns_dict.values()),
            ["db_name", "table_name", "column_name", "display_name", "alias", "type", "category", "tag", "description"],
        )

        success = tables_ok and common_ok and spec_ok
        if success:
            self._clear_cache()
            logger.debug(f"Successfully saved columns for entity {table_name}")
        return success
