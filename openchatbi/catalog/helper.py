from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import requests
from sqlalchemy import Engine, create_engine

from openchatbi.catalog.token_service import apply_token_for_user
from openchatbi.utils import log

if TYPE_CHECKING:
    from openchatbi.catalog.catalog_store import CatalogStore

logger = logging.getLogger(__name__)


def get_requests_session(token: str, header_extra_params: dict) -> requests.Session:
    """Create HTTP session with bearer token authentication."""
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})
    if header_extra_params:
        session.headers.update(header_extra_params)
    return session


def _create_sql_engine(data_warehouse_config: dict[str, Any]) -> Engine:
    """Create a SQLAlchemy engine from *data_warehouse_config*."""
    database_uri = data_warehouse_config.get("uri")

    engine_args: dict[str, Any] = {"echo": True}

    if "presto" in database_uri and "token_service" in data_warehouse_config:
        token_service = data_warehouse_config.get("token_service")
        user_name = data_warehouse_config.get("user_name")
        password = data_warehouse_config.get("password")
        header_extra_params = data_warehouse_config.get("header_extra_params", {})
        token = apply_token_for_user(token_service, user_name, password)
        log(f"Applied presto token: {token} for user: {user_name}")
        engine_args["connect_args"] = {
            "protocol": "https",
            "requests_session": get_requests_session(token, header_extra_params),
        }
        database_uri = database_uri.format(user_name=user_name)

    return create_engine(database_uri, **engine_args)


def _create_es_client(data_warehouse_config: dict[str, Any]) -> Any:
    """Create an Elasticsearch client from *data_warehouse_config*."""
    from elasticsearch import Elasticsearch

    uri = data_warehouse_config.get("uri", "http://localhost:9200")
    hosts = [uri] if isinstance(uri, str) else uri
    kwargs: dict[str, Any] = {}

    api_key = data_warehouse_config.get("api_key")
    if api_key:
        kwargs["api_key"] = api_key

    basic_auth_user = data_warehouse_config.get("user_name")
    basic_auth_pass = data_warehouse_config.get("password")
    if basic_auth_user and basic_auth_pass:
        kwargs["basic_auth"] = (basic_auth_user, basic_auth_pass)

    verify_certs = data_warehouse_config.get("verify_certs", True)
    kwargs["verify_certs"] = verify_certs

    return Elasticsearch(hosts, **kwargs)


def create_engine_instance(data_warehouse_config: dict[str, Any]) -> Any:
    """Create the appropriate engine / client based on *source_type*.

    Currently supports:
      - ``sql`` (default): SQLAlchemy Engine

    Future source types (elasticsearch, mongodb, …) will be dispatched here.

    Args:
        data_warehouse_config: Configuration dict. The ``source_type`` key
            determines which backend to use.  Defaults to ``"sql"``.

    Returns:
        An engine / client instance matching the source type.
    """
    source_type = data_warehouse_config.get("source_type", "sql")

    if source_type == "sql":
        return _create_sql_engine(data_warehouse_config)

    if source_type == "elasticsearch":
        return _create_es_client(data_warehouse_config)

    raise NotImplementedError(
        f"Unsupported data warehouse source_type: {source_type!r}. "
        "Supported: 'sql', 'elasticsearch'."
    )


def _load_catalog_from_sql(catalog_store: "CatalogStore") -> bool:
    from openchatbi.catalog.loader.mysql_loader import MysqlDataCatalogLoader

    data_warehouse_config = catalog_store.get_data_warehouse_config()
    include_tables = data_warehouse_config.get("include_entities") or data_warehouse_config.get("include_tables")
    database_name = data_warehouse_config.get("database_name", "default")
    engine = catalog_store.get_engine()

    loader = MysqlDataCatalogLoader(engine, include_tables)
    return loader.save_to_catalog_store(catalog_store, database_name)


def _load_catalog_from_elasticsearch(catalog_store: "CatalogStore") -> bool:
    from openchatbi.catalog.loader.es_loader import EsDataCatalogLoader

    data_warehouse_config = catalog_store.get_data_warehouse_config()
    include_indices = data_warehouse_config.get("include_entities") or data_warehouse_config.get("include_indices")
    database_name = data_warehouse_config.get("database_name", "default")
    client = catalog_store.get_engine()

    loader = EsDataCatalogLoader(client, include_indices)
    return loader.save_to_catalog_store(catalog_store, database_name)


def _load_catalog_from_mongodb(catalog_store: "CatalogStore") -> bool:
    raise NotImplementedError(
        "MongoDB catalog loading is not yet implemented. "
        "Implement a MongoDB loader and wire it here."
    )


def load_catalog_from_data_warehouse(catalog_store: "CatalogStore") -> bool:
    """Load catalog data from a data warehouse.

    Dispatches to the appropriate loader based on *source_type* in the
    data warehouse configuration (``"sql"``, ``"elasticsearch"``,
    ``"mongodb"``).

    Args:
        catalog_store: Target catalog store.

    Returns:
        ``True`` on success.
    """
    data_warehouse_config = catalog_store.get_data_warehouse_config()
    source_type = data_warehouse_config.get("source_type", "sql")

    _LOADERS: dict[str, Any] = {
        "sql": _load_catalog_from_sql,
        "elasticsearch": _load_catalog_from_elasticsearch,
        "mongodb": _load_catalog_from_mongodb,
    }

    loader_fn = _LOADERS.get(source_type)
    if loader_fn is None:
        raise NotImplementedError(
            f"Unsupported data warehouse source_type: {source_type!r}. "
            f"Supported: {list(_LOADERS.keys())}."
        )

    try:
        return loader_fn(catalog_store)
    except NotImplementedError:
        raise
    except Exception as e:
        uri = data_warehouse_config.get("uri", "<unknown>")
        logger.error(f"Failed to import catalog from data warehouse (source_type={source_type!r}, uri={uri}): {e}")
        return False
