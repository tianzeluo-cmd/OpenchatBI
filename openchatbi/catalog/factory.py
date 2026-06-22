import logging
import os

from openchatbi.catalog.catalog_loader import load_catalog_from_data_warehouse
from openchatbi.catalog.catalog_store import CatalogStore
from openchatbi.catalog.registry import create_catalog_store_from_registry, get_registered_store_types

# Ensure built-in store implementations are registered on import
import openchatbi.catalog.store  # noqa: F401

logger = logging.getLogger(__name__)


def create_catalog_store(
    store_type: str, auto_load: bool = True, data_warehouse_config: dict = None, **kwargs
) -> CatalogStore:
    """Create a CatalogStore instance via the registry.

    Args:
        store_type: Registered store type identifier (e.g. ``"file_system"``).
        auto_load: Whether to autoload from data warehouse when catalog is empty.
        data_warehouse_config: Data warehouse configuration dictionary.
        **kwargs: Forwarded to the store class constructor.

    Returns:
        A configured :class:`CatalogStore` instance.

    Raises:
        ValueError: If *store_type* is not registered.
    """
    # Resolve relative data_path for file-system based stores
    if "data_path" in kwargs:
        data_path = kwargs["data_path"]
        if not data_path.startswith("/"):
            kwargs["data_path"] = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))), data_path
            )

    catalog_store = create_catalog_store_from_registry(
        store_type, data_warehouse_config=data_warehouse_config, **kwargs
    )

    if auto_load:
        _auto_load_catalog_if_needed(catalog_store)

    return catalog_store


def _auto_load_catalog_if_needed(catalog_store: CatalogStore) -> None:
    """Autoload catalog from data warehouse if catalog files are missing or empty."""
    if not catalog_store.check_exists():
        logger.info("Catalog files missing or empty, attempting to load from data warehouse...")

        try:
            data_warehouse_config = catalog_store.get_data_warehouse_config()
            if not data_warehouse_config:
                logger.warning("No data warehouse configuration found, skipping autoload")
                return

            warehouse_uri = data_warehouse_config.get("uri")
            if not warehouse_uri:
                logger.warning("No data warehouse URI found in configuration, skipping autoload")
                return

            success = load_catalog_from_data_warehouse(catalog_store)

            if success:
                logger.info("Successfully loaded catalog from data warehouse")
            else:
                logger.error("Failed to load catalog from data warehouse")
                raise Exception("Failed to load catalog from data warehouse")

        except Exception as e:
            logger.warning(f"Autoload from data warehouse failed: {e}")
            raise Exception("Failed to load catalog from data warehouse") from e
