"""Runtime-scoped configuration helpers for SDK usage."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from openchatbi.config_loader import Config


_runtime_config: ContextVar["Config | None"] = ContextVar("openchatbi_runtime_config", default=None)
_runtime_sop_docs_dir: ContextVar[Path | None] = ContextVar("openchatbi_runtime_sop_docs_dir", default=None)


def get_runtime_config() -> "Config | None":
    """Return the runtime-scoped config override, if any."""
    return _runtime_config.get()


def get_runtime_sop_docs_dir() -> Path | None:
    """Return the runtime-scoped SOP directory override, if any."""
    return _runtime_sop_docs_dir.get()


@contextmanager
def runtime_session(config: "Config", sop_docs_dir: str | Path | None = None) -> Iterator[None]:
    """Temporarily bind config and SOP directory for the current execution context."""
    config_token: Token = _runtime_config.set(config)
    sop_token: Token | None = None
    if sop_docs_dir is not None:
        sop_token = _runtime_sop_docs_dir.set(Path(sop_docs_dir).expanduser().resolve())
    try:
        yield
    finally:
        _runtime_config.reset(config_token)
        if sop_token is not None:
            _runtime_sop_docs_dir.reset(sop_token)
