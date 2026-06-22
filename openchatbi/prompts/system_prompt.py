"""System prompt templates and business configuration."""

from openchatbi import config
from openchatbi.prompts.manager import get_prompt_text

# Global cache variables for lazy loading (only for file I/O operations)
_dialect_rules_cache = None
_agent_prompt_template_cache = None
_extraction_prompt_template_cache = None
_table_selection_prompt_template_cache = None
_text2sql_prompt_template_cache = None
_visualization_prompt_template_cache = None
_summary_prompt_template_cache = None
_router_prompt_template_cache = None
_es_table_selection_prompt_template_cache = None


def get_basic_knowledge():
    """Get basic knowledge from config."""
    try:
        return config.get().bi_config.get("basic_knowledge_glossary", "")
    except ValueError:
        return ""


def get_data_warehouse_introduction():
    """Get data warehouse introduction from config."""
    try:
        return config.get().bi_config.get("data_warehouse_introduction", "")
    except ValueError:
        return ""


def get_agent_extra_tool_use_rule():
    """Get agent extra tool use rule from config."""
    try:
        return config.get().bi_config.get("extra_tool_use_rule", "")
    except ValueError:
        return ""


def get_organization():
    """Get organization from config."""
    try:
        return config.get().organization
    except ValueError:
        return "The Company"


def get_dialect_rules():
    """Get SQL dialect rules with lazy loading and caching."""
    global _dialect_rules_cache
    if _dialect_rules_cache is None:
        _dialect_rules_cache = {}
        _dialect_rules_cache["presto"] = get_prompt_text("sql_dialect_presto")
    return _dialect_rules_cache


def get_agent_prompt_template() -> str:
    """Get agent prompt template with caching."""
    global _agent_prompt_template_cache
    if _agent_prompt_template_cache is None:
        prompt = get_prompt_text("agent_prompt")
        _agent_prompt_template_cache = (
            prompt.replace("[organization]", get_organization())
            .replace("[basic_knowledge_glossary]", get_basic_knowledge())
            .replace("[extra_tool_use_rule]", get_agent_extra_tool_use_rule())
        )
    return _agent_prompt_template_cache


def get_extraction_prompt_template() -> str:
    """Get extraction prompt template with caching."""
    global _extraction_prompt_template_cache
    if _extraction_prompt_template_cache is None:
        prompt = get_prompt_text("extraction_prompt")
        _extraction_prompt_template_cache = prompt.replace("[organization]", get_organization()).replace(
            "[basic_knowledge_glossary]", get_basic_knowledge()
        )
    return _extraction_prompt_template_cache


def get_table_selection_prompt_template() -> str:
    """Get table selection prompt template with caching."""
    global _table_selection_prompt_template_cache
    if _table_selection_prompt_template_cache is None:
        prompt = get_prompt_text("schema_linking_prompt")
        _table_selection_prompt_template_cache = (
            prompt.replace("[organization]", get_organization())
            .replace("[basic_knowledge_glossary]", get_basic_knowledge())
            .replace("[data_warehouse_introduction]", get_data_warehouse_introduction())
        )
    return _table_selection_prompt_template_cache


def get_es_table_selection_prompt_template() -> str:
    """Get Elasticsearch schema selection prompt template with caching."""
    global _es_table_selection_prompt_template_cache
    if _es_table_selection_prompt_template_cache is None:
        prompt = get_prompt_text("es_schema_linking_prompt")
        _es_table_selection_prompt_template_cache = (
            prompt.replace("[organization]", get_organization())
            .replace("[basic_knowledge_glossary]", get_basic_knowledge())
        )
    return _es_table_selection_prompt_template_cache


def get_text2sql_prompt_template() -> str:
    """Get text2sql prompt template with caching."""
    global _text2sql_prompt_template_cache
    if _text2sql_prompt_template_cache is None:
        prompt = get_prompt_text("text2sql_prompt")
        _text2sql_prompt_template_cache = (
            prompt.replace("[organization]", get_organization())
            .replace("[basic_knowledge_glossary]", get_basic_knowledge())
            .replace("[data_warehouse_introduction]", get_data_warehouse_introduction())
        )
    return _text2sql_prompt_template_cache


def get_visualization_prompt_template() -> str:
    """Get visualization prompt template with caching."""
    global _visualization_prompt_template_cache
    if _visualization_prompt_template_cache is None:
        _visualization_prompt_template_cache = get_prompt_text("visualization_prompt")
    return _visualization_prompt_template_cache


def get_summary_prompt_template() -> str:
    """Get summary prompt template with caching."""
    global _summary_prompt_template_cache
    if _summary_prompt_template_cache is None:
        _summary_prompt_template_cache = get_prompt_text("summary_prompt")
    return _summary_prompt_template_cache


def get_router_prompt_template() -> str:
    """Get router prompt template with caching."""
    global _router_prompt_template_cache
    if _router_prompt_template_cache is None:
        _router_prompt_template_cache = get_prompt_text("router_prompt")
    return _router_prompt_template_cache


def get_text2sql_dialect_prompt_template(dialect: str) -> str:
    """Get text2sql prompt template for specific SQL dialect."""
    prompt = get_text2sql_prompt_template()
    if not prompt:
        prompt = "Generate SQL query for the given question in [dialect] dialect."

    dialect_rules = get_dialect_rules()
    prompt = prompt.replace("[dialect]", dialect).replace("[sql_dialect_rules]", dialect_rules.get(dialect, ""))
    return prompt


def reset_cache():
    """Reset all cached values. Useful for testing."""
    global _dialect_rules_cache, _agent_prompt_template_cache
    global _extraction_prompt_template_cache, _table_selection_prompt_template_cache
    global _text2sql_prompt_template_cache, _visualization_prompt_template_cache
    global _summary_prompt_template_cache, _router_prompt_template_cache, _es_table_selection_prompt_template_cache

    _dialect_rules_cache = None
    _agent_prompt_template_cache = None
    _extraction_prompt_template_cache = None
    _table_selection_prompt_template_cache = None
    _text2sql_prompt_template_cache = None
    _visualization_prompt_template_cache = None
    _summary_prompt_template_cache = None
    _router_prompt_template_cache = None
    _es_table_selection_prompt_template_cache = None
