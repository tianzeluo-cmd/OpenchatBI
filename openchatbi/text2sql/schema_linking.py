"""Schema linking module for multi-source entity selection."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from openchatbi.catalog import CatalogStore
from openchatbi.constants import datetime_format
from openchatbi.graph_state import SQLGraphState, build_source_state_update, get_source_state
from openchatbi.prompts.system_prompt import (
    get_es_table_selection_prompt_template,
    get_table_selection_prompt_template,
)
from openchatbi.utils import extract_json_from_answer, log

_SCHEMA_LINKER_REGISTRY: dict[str, Callable[[BaseChatModel, CatalogStore], Callable]] = {}


def register_schema_linker(source_type: str):
    """Register a schema-linker factory for a specific source type."""

    def decorator(factory: Callable[[BaseChatModel, CatalogStore], Callable]) -> Callable[[BaseChatModel, CatalogStore], Callable]:
        _SCHEMA_LINKER_REGISTRY[source_type] = factory
        return factory

    return decorator


def schema_linking(llm: BaseChatModel, catalog: CatalogStore) -> Callable:
    """Create the schema-linking node for the catalog source type."""
    source_type = catalog.get_data_warehouse_config().get("source_type", "sql")
    factory = _SCHEMA_LINKER_REGISTRY.get(source_type)
    if factory is None:
        raise ValueError(
            f"No schema linker registered for source type {source_type!r}. "
            f"Available: {list(_SCHEMA_LINKER_REGISTRY.keys())}"
        )
    return factory(llm, catalog)


def _flatten_mapping_properties(properties: dict[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for name, prop in properties.items():
        full_name = f"{prefix}.{name}" if prefix else name
        if "properties" in prop:
            fields.extend(_flatten_mapping_properties(prop["properties"], full_name))
        else:
            fields.append(
                {
                    "field_name": full_name,
                    "type": prop.get("type", "object"),
                    "description": prop.get("description", ""),
                    "display_name": prop.get("display_name", full_name),
                    "category": prop.get("category", "field"),
                }
            )
    return fields


def _normalize_fields(meta: dict[str, Any]) -> list[dict[str, Any]]:
    fields = meta.get("fields")
    if isinstance(fields, list):
        normalized: list[dict[str, Any]] = []
        for field in fields:
            if not isinstance(field, dict):
                continue
            normalized.append(
                {
                    **field,
                    "field_name": field.get("field_name") or field.get("column_name", ""),
                    "display_name": field.get("display_name") or field.get("field_name") or field.get("column_name", ""),
                    "description": field.get("description", ""),
                    "category": field.get("category", "field"),
                    "type": field.get("type", ""),
                }
            )
        return normalized

    mapping = meta.get("mapping", {})
    properties = mapping.get("properties", {})
    if isinstance(properties, dict):
        return _flatten_mapping_properties(properties)
    return []


def _tokenize(*parts: Any) -> set[str]:
    tokens: set[str] = set()
    for part in parts:
        if part is None:
            continue
        if isinstance(part, str):
            for token in part.replace(".", " ").replace("_", " ").split():
                token = token.strip().lower()
                if token:
                    tokens.add(token)
        elif isinstance(part, list):
            tokens.update(_tokenize(*part))
        elif isinstance(part, dict):
            tokens.update(_tokenize(*part.values()))
    return tokens


def _score_entity(entity_name: str, meta: dict[str, Any], fields: list[dict[str, Any]], tokens: set[str]) -> int:
    haystacks = [
        entity_name,
        meta.get("description", ""),
        meta.get("selection_rule", ""),
        meta.get("query_rule", ""),
    ]
    for field in fields:
        haystacks.extend(
            [
                field.get("field_name", ""),
                field.get("display_name", ""),
                field.get("description", ""),
                field.get("category", ""),
            ]
        )

    score = 0
    lowered_haystacks = [str(item).lower() for item in haystacks if item]
    for token in tokens:
        score += sum(1 for item in lowered_haystacks if token in item)
    return score


def _filter_candidate_entities(
    catalog: CatalogStore,
    info_entities: dict[str, Any],
    invalid_entities: set[str] | None = None,
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    invalid_entities = invalid_entities or set()
    all_meta = catalog.get_metadata()
    keywords = info_entities.get("keywords", [])
    dimensions = info_entities.get("dimensions", [])
    metrics = info_entities.get("metrics", [])
    query_tokens = _tokenize(keywords, dimensions, metrics, info_entities.get("rewrite_question", ""))

    start_time = info_entities.get("start_time")
    if start_time:
        try:
            start_time = datetime.strptime(start_time, datetime_format)
        except ValueError:
            start_time = None

    scored_entities: list[tuple[int, str, dict[str, Any], list[dict[str, Any]]]] = []
    for entity_name, meta in all_meta.items():
        if entity_name in invalid_entities:
            continue
        if start_time and meta.get("start_time"):
            try:
                if datetime.strptime(meta["start_time"], datetime_format) > start_time:
                    continue
            except ValueError:
                pass
        fields = _normalize_fields(meta)
        score = _score_entity(entity_name, meta, fields, query_tokens)
        if score > 0:
            scored_entities.append((score, entity_name, meta, fields))

    if not scored_entities:
        for entity_name, meta in all_meta.items():
            if entity_name in invalid_entities:
                continue
            scored_entities.append((0, entity_name, meta, _normalize_fields(meta)))

    scored_entities.sort(key=lambda item: (-item[0], item[1]))
    top_entities = scored_entities[:8]
    return {entity_name: (meta, fields) for _, entity_name, meta, fields in top_entities}


def _example_retrieval(catalog: CatalogStore, query: str, candidate_entities: set[str]) -> dict[str, list[str]]:
    valid_examples: dict[str, list[str]] = {}
    for question, selected_entities in catalog.get_query_selection_examples():
        if not question:
            continue
        overlap = [entity for entity in selected_entities if entity in candidate_entities]
        if overlap:
            valid_examples[question] = overlap
    return valid_examples


def _build_generic_selection_prompt(
    related_entities: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    similar_examples: dict[str, list[str]],
    *,
    entity_label_plural: str,
    item_key: str,
) -> str:
    examples_text = "\n".join(
        f"- Question: {example}\n  Selected {entity_label_plural}: {selected_entities}"
        for example, selected_entities in similar_examples.items()
    ) or "(none)"

    entity_descs: list[str] = []
    for entity_name, (meta, fields) in related_entities.items():
        field_lines = "\n".join(
            f"- {field.get('category', 'field')}({field.get('field_name', '')}, "
            f"{field.get('display_name', '')}, \"{field.get('description', '')}\", {field.get('type', '')})"
            for field in fields
        ) or "- (no fields available)"
        description = meta.get("description", "")
        selection_rule = meta.get("selection_rule") or meta.get("query_rule", "")
        rule_part = f"\n### Rule:\n{selection_rule}" if selection_rule else ""
        entity_descs.append(
            f"## {item_key.title()}: {entity_name}\n"
            f"### Description:\n{description}{rule_part}\n"
            f"### Fields:\n{field_lines}"
        )

    return (
        f"You are selecting the most appropriate {entity_label_plural} for a query.\n"
        f"Only choose from the candidate {entity_label_plural} below.\n"
        f"Output strict JSON with keys `reasoning` and `{entity_label_plural}`.\n\n"
        f"# Candidate {entity_label_plural.title()}\n"
        f"{chr(10).join(entity_descs)}\n\n"
        f"# Similar Examples\n"
        f"{examples_text}\n\n"
        f"# Output Format\n"
        f"Return JSON like:\n"
        f'{{"reasoning":"...","{entity_label_plural}":[{{"{item_key}":"name","columns":["field_a"]}}]}}'
    )


def _build_selection_prompt_from_template(
    *,
    prompt_template: str,
    related_entities: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    similar_examples: dict[str, list[str]],
    result_key: str,
    item_key: str,
) -> str:
    examples_text = "\n".join(
        f"<example>\nQuestion: {example}\nSelected {result_key}: {selected_entities}\n</example>"
        for example, selected_entities in similar_examples.items()
    ) or "(none)"

    entity_descs: list[str] = []
    for entity_name, (meta, fields) in related_entities.items():
        if item_key == "table":
            field_lines = "\n".join(
                f'    Column("{field.get("field_name", "")}", {field.get("type", "")}, '
                f'{field.get("display_name", "")}, "{field.get("description", "")}"),'
                for field in fields
            ) or "    (no columns available)"
            entity_descs.append(
                f"## Table {entity_name}\n"
                f"{meta.get('description', '')}\n"
                f"{meta.get('selection_rule') or meta.get('query_rule', '')}\n"
                f"### Columns\n[\n{field_lines}\n]"
            )
        else:
            field_lines = "\n".join(
                f"- {field.get('field_name', '')} ({field.get('type', '')})"
                for field in fields
            ) or "- (no fields available)"
            entity_descs.append(
                f"## Index: {entity_name}\n"
                f"{meta.get('description', '')}\n"
                f"{meta.get('selection_rule') or meta.get('query_rule', '')}\n"
                f"### Fields\n{field_lines}"
            )

    placeholder = "[tables]" if item_key == "table" else "[indices]"
    return prompt_template.replace(placeholder, "\n\n".join(entity_descs)).replace("[examples]", examples_text)


def _verify_selection(selected_entities: list[dict[str, Any]], candidate_entities: set[str], item_key: str) -> bool:
    if not selected_entities:
        return False
    for item in selected_entities:
        if item.get(item_key) not in candidate_entities:
            return False
    return True


def _call_llm_select(
    llm: BaseChatModel,
    *,
    system_prompt: str,
    messages: list[Any],
    question: str,
    candidate_entities: set[str],
    result_key: str,
    item_key: str,
) -> dict[str, Any]:
    log(f"Selecting appropriate {result_key}...")
    prompt_messages = list(messages) + [HumanMessage(f"Please select the appropriate {result_key} for the question: {question}")]

    retry_count = 0
    while retry_count < 3:
        try:
            response = llm.invoke([SystemMessage(system_prompt)] + prompt_messages)
            result = extract_json_from_answer(response.content)
            selected_entities = result.get(result_key)
            if _verify_selection(selected_entities, candidate_entities, item_key):
                return {result_key: selected_entities}

            invalid_names = []
            if isinstance(selected_entities, list):
                invalid_names = [str(item.get(item_key, "")) for item in selected_entities]
            prompt_messages.append(
                HumanMessage(
                    f"The selected {item_key} values {invalid_names} are not valid. "
                    f"Only choose from {sorted(candidate_entities)} and try again."
                )
            )
        except Exception as e:
            log(str(e))
        retry_count += 1
    return {}


def _create_generic_schema_linker(
    llm: BaseChatModel,
    catalog: CatalogStore,
    *,
    source_type: str,
    result_key: str,
    item_key: str,
    entity_label_plural: str,
    prompt_template_loader: Callable[[], str] | None = None,
) -> Callable:
    def _select(state: SQLGraphState) -> dict:
        source_state = get_source_state(state, source_type)
        if not source_state.get("rewrite_question"):
            log("Missing rewrite question, skipping schema linking.")
            return {}

        messages = source_state["messages"]
        question = source_state["rewrite_question"]
        info_entities = dict(source_state.get("info_entities", {}))
        info_entities.setdefault("rewrite_question", question)

        related_entities = _filter_candidate_entities(catalog, info_entities)
        candidate_entities = set(related_entities.keys())
        if not candidate_entities:
            log(f"No candidate {entity_label_plural} found for schema linking.")
            return {}

        similar_examples = _example_retrieval(catalog, " ".join(info_entities.get("keywords", [])), candidate_entities)
        if prompt_template_loader is not None:
            system_prompt = _build_selection_prompt_from_template(
                prompt_template=prompt_template_loader(),
                related_entities=related_entities,
                similar_examples=similar_examples,
                result_key=result_key,
                item_key=item_key,
            )
        else:
            system_prompt = _build_generic_selection_prompt(
                related_entities,
                similar_examples,
                entity_label_plural=entity_label_plural,
                item_key=item_key,
            )
        result = _call_llm_select(
            llm,
            system_prompt=system_prompt,
            messages=messages,
            question=question,
            candidate_entities=candidate_entities,
            result_key=result_key,
            item_key=item_key,
        )
        if not result:
            return {}
        selected_entities = result.get(result_key, [])
        selected_names = [item.get(item_key, "") for item in selected_entities if isinstance(item, dict)]
        log(f"Selected {result_key}: {selected_names}")
        return build_source_state_update(state, result, source_type)

    return _select


@register_schema_linker("sql")
@register_schema_linker("mysql")
def _create_sql_schema_linker(llm: BaseChatModel, catalog: CatalogStore) -> Callable:
    return _create_generic_schema_linker(
        llm,
        catalog,
        source_type=catalog.get_data_warehouse_config().get("source_type", "sql"),
        result_key="tables",
        item_key="table",
        entity_label_plural="tables",
        prompt_template_loader=get_table_selection_prompt_template,
    )


@register_schema_linker("elasticsearch")
def _create_es_schema_linker(llm: BaseChatModel, catalog: CatalogStore) -> Callable:
    return _create_generic_schema_linker(
        llm,
        catalog,
        source_type="elasticsearch",
        result_key="indices",
        item_key="index",
        entity_label_plural="indices",
        prompt_template_loader=get_es_table_selection_prompt_template,
    )
