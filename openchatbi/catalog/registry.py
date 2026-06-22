"""Registry for CatalogStore implementations.
Use the :func:`register_catalog_store` decorator to register a new store type::
    @register_catalog_store("file_system")
    class FileSystemCatalogStore(CatalogStore):
        ...
Then create instances via :func:`create_catalog_store_from_registry`.
"""
from __future__ import annotations
import logging
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from openchatbi.catalog.catalog_store import CatalogStore
logger = logging.getLogger(__name__)
_CATALOG_STORE_REGISTRY: dict[str, type[CatalogStore]] = {}
def register_catalog_store(store_type: str):
    """Class decorator that registers a :class:`CatalogStore` implementation.
    Args:
        store_type: Short identifier used in config (e.g. ``"file_system"``).
    """
    def decorator(cls):
        if store_type in _CATALOG_STORE_REGISTRY:
            logger.warning(
                "Overwriting existing CatalogStore registration for %r: %s -> %s",
                store_type,
                _CATALOG_STORE_REGISTRY[store_type].__name__,
                cls.__name__,
            )
        _CATALOG_STORE_REGISTRY[store_type] = cls
        return cls
    return decorator
def get_registered_store_types() -> list[str]:
    """Return all registered store type identifiers."""
    return list(_CATALOG_STORE_REGISTRY.keys())
def create_catalog_store_from_registry(store_type: str, **kwargs) -> CatalogStore:
    """Instantiate a registered :class:`CatalogStore`.
    Args:
        store_type: Identifier that was passed to :func:`register_catalog_store`.
        **kwargs: Forwarded to the store class constructor.
    Raises:
        ValueError: If *store_type* has not been registered.
    """
    cls = _CATALOG_STORE_REGISTRY.get(store_type)
    if cls is None:
        raise ValueError(
            f"Unknown catalog store type: {store_type!r}. "
            f"Available: {get_registered_store_types()}"
        )
    return cls(**kwargs)