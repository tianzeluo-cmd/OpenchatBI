import logging
from typing import Any

from sqlalchemy import MetaData, inspect
from sqlalchemy.engine import Engine

from openchatbi.catalog.catalog_store import CatalogStore

logger = logging.getLogger(__name__)


class MysqlDataCatalogLoader:
    """Load data catalog from a SQL data warehouse and save to a CatalogStore.

    This loader uses SQLAlchemy to introspect table/column metadata.
    For non-SQL data sources (Elasticsearch, MongoDB, …), implement
    a dedicated loader and register it accordingly.
    """

    def __init__(self, engine: Engine, include_tables: list[str] | None = None):
        self.engine = engine
        self.include_tables = include_tables
        self.metadata = MetaData()
        self.inspector = inspect(engine)

    def get_tables_and_columns(self) -> dict[str, list[dict[str, Any]]]:
        """Extract table and column metadata using SQLAlchemy inspector."""
        try:
            tables_columns: dict[str, list[dict[str, Any]]] = {}

            table_names = self.inspector.get_table_names()

            if self.include_tables:
                table_names = [n for n in table_names if n in self.include_tables]

            logger.info(f"Found {len(table_names)} tables to process")

            for table_name in table_names:
                try:
                    columns = self.inspector.get_columns(table_name)
                    column_list = []
                    for column in columns:
                        is_common_column = column not in ("id", "name", "type", "status")
                        column_info = {
                            "column_name": column["name"],
                            "display_name": "",
                            "alias": "",
                            "type": str(column["type"]),
                            "category": "",
                            "tag": "",
                            "description": column.get("comment", "") or "",
                            "dimension_table": "",
                            "default": str(column.get("default", "")) if column.get("default") is not None else "",
                            "is_common": is_common_column,
                        }
                        column_list.append(column_info)

                    tables_columns[table_name] = column_list
                    logger.debug(f"Processed table {table_name} with {len(column_list)} columns")

                except Exception as e:
                    logger.error(f"Failed to process table {table_name}: {e}")
                    continue

            logger.info(f"Successfully processed {len(tables_columns)} tables")
            return tables_columns

        except Exception as e:
            logger.error(f"Failed to get tables and columns from data warehouse: {e}")
            return {}

    def get_table_indexes(self, table_name: str) -> list[dict[str, Any]]:
        try:
            return self.inspector.get_indexes(table_name)
        except Exception as e:
            logger.warning(f"Failed to get indexes for table {table_name}: {e}")
            return []

    def get_foreign_keys(self, table_name: str) -> list[dict[str, Any]]:
        try:
            return self.inspector.get_foreign_keys(table_name)
        except Exception as e:
            logger.warning(f"Failed to get foreign keys for table {table_name}: {e}")
            return []

    def save_to_catalog_store(
        self, catalog_store: CatalogStore, database_name: str | None = None, update: bool = False
    ) -> bool:
        """Extract warehouse metadata and persist via *catalog_store*."""
        try:
            if database_name is None:
                database_name = "default"

            tables_columns = self.get_tables_and_columns()

            if not tables_columns:
                logger.warning("No tables found in data warehouse")
                return True

            success_count = 0
            total_count = len(tables_columns)

            for table_name, columns in tables_columns.items():
                try:
                    table_comment = ""
                    try:
                        comment_info = self.inspector.get_table_comment(table_name)
                        table_comment = comment_info.get("text", "") if comment_info else ""
                    except Exception:
                        pass

                    full_entity_name = f"{database_name}.{table_name}" if database_name else table_name
                    metadata = {
                        full_entity_name: {
                            "description": table_comment,
                            "selection_rule": "",
                            "query_rule": "",
                            "fields": columns,
                        }
                    }
                    if catalog_store.save_metadata(metadata):
                        success_count += 1
                        logger.info(f"Successfully loaded entity: {full_entity_name}")
                    else:
                        logger.error(f"Failed to load entity: {full_entity_name}")

                    catalog_store.save_query_examples(
                        table_name, [{"question": "null", "answer": "null"}], database_name
                    )

                except Exception as e:
                    logger.error(f"Error loading table {table_name}: {e}")

            catalog_store.save_query_selection_examples([("", [])])

            logger.info(f"Load completed: {success_count}/{total_count} entities loaded successfully")
            return success_count == total_count

        except Exception as e:
            logger.error(f"Failed to load data warehouse to catalog store: {e}")
            return False
