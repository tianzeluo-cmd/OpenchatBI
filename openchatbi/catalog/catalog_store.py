from abc import ABC, abstractmethod
from typing import Any


class CatalogStore(ABC):
    """Abstract base class defining the storage interface for data catalog.

    Supports multiple data source types (SQL databases, Elasticsearch, MongoDB, etc.)
    through a unified metadata interface.

    Metadata is organized by "entity" — a generic term for:
      - SQL: table
      - Elasticsearch: index
      - MongoDB: collection

    Each entity has associated fields (columns, mapping properties, schema fields)
    described by dicts containing at least ``field_name`` and ``type``.
    """

    # ------------------------------------------------------------------
    # Configuration & engine
    # ------------------------------------------------------------------

    @abstractmethod
    def get_data_warehouse_config(self) -> dict:
        """Return the data warehouse configuration dictionary."""
        ...

    @abstractmethod
    def get_engine(self) -> Any:
        """Return the underlying engine / client for the data source.

        The concrete type depends on the data source:
          - SQL databases: ``sqlalchemy.engine.Engine``
          - Elasticsearch: ``elasticsearch.Elasticsearch``
          - MongoDB: ``pymongo.MongoClient``
        """
        ...

    # ------------------------------------------------------------------
    # Metadata (entity info + fields)
    # ------------------------------------------------------------------

    @abstractmethod
    def get_metadata(self, entity: str | None = None, database: str | None = None) -> dict:
        """Return metadata for entities.

        Args:
            entity: Entity name (table / index / collection).  When *None*,
                return metadata for **all** entities.
            database: Optional database / namespace scope.

        Returns:
            - When *entity* is ``None``::

                {
                    "orders": {"description": "...", "fields": [...], ...},
                    "users":  {"description": "...", "fields": [...], ...},
                }

            - When *entity* is given, return that single entity's dict::

                {"description": "...", "fields": [...], ...}
        """
        ...

    @abstractmethod
    def save_metadata(self, info: dict[str, Any]) -> bool:
        """Persist metadata for one or more entities.

        Args:
            info: A dict whose structure matches the return value of
                :meth:`get_metadata`.  Implementations decide how to
                interpret and store the content.

        Returns:
            ``True`` on success.
        """
        ...

    # ------------------------------------------------------------------
    # Query examples  (question → correct query statement)
    # ------------------------------------------------------------------

    @abstractmethod
    def get_query_examples(
        self, entity: str | None = None, database: str | None = None
    ) -> list[tuple[str, str, list[str]]]:
        """Return query examples.

        Each example is a 3-tuple ``(question, query_statement, [entity_names])``.

        Args:
            entity: Filter to a specific entity, or *None* for all.
            database: Optional database / namespace scope.
        """
        ...

    @abstractmethod
    def save_query_examples(
        self, entity: str, examples: list[dict[str, str]], database: str | None = None
    ) -> bool:
        """Save query examples for an entity.

        Args:
            entity: Entity name.
            examples: List of dicts with ``question`` and ``answer`` keys.
            database: Optional database / namespace.

        Returns:
            ``True`` on success.
        """
        ...

    # ------------------------------------------------------------------
    # Query selection examples  (question → entities to select)
    # ------------------------------------------------------------------

    @abstractmethod
    def get_query_selection_examples(self) -> list[tuple[str, list[str]]]:
        """Return query-selection examples.

        Each example is a 2-tuple ``(question, [entity_names])``.
        """
        ...

    @abstractmethod
    def save_query_selection_examples(self, examples: list[tuple[str, list[str]]]) -> bool:
        """Persist query-selection examples.

        Args:
            examples: List of ``(question, [entity_names])`` tuples.

        Returns:
            ``True`` on success.
        """
        ...

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    @abstractmethod
    def check_exists(self) -> bool:
        """Check whether the catalog store already contains data.

        Returns:
            ``True`` if catalog data exists.
        """
        ...

    # ------------------------------------------------------------------
    # Convenience (non-abstract)
    # ------------------------------------------------------------------

    def get_entity_list(self, database: str | None = None) -> list[str]:
        """Return the list of entity names.

        Default implementation delegates to :meth:`get_metadata`.
        Subclasses may override for efficiency.
        """
        return list(self.get_metadata(database=database).keys())


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def split_db_table_name(table: str, database: str | None = None) -> tuple[str, str, str]:
    """
    Split full table name into db name and table name
    Args:
        table (str): if database is None, should be full table name like `db.table`, otherwise should be only table name
        database (Optional[str]): Database name
    Returns:
        Tuple[str, str, str]: full_table_name, db_name, table_name

    """
    full_table_name = table
    if database is not None and "." not in table:
        full_table_name = f"{database}.{table}"
    if "." in full_table_name:
        db_name, table_name = full_table_name.rsplit(".", 1)
    else:
        db_name = ""
        table_name = full_table_name
    return full_table_name, db_name, table_name