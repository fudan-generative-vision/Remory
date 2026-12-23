"""Generation policy for summary-concat checkpoints, independent of actor turns."""

from copy import deepcopy


# Storage capacity is not a generation budget. One generated token also
# creates a residual position, and the next turn restores both.
WRITER_LIMIT = 4608

PROMPT = (
    "Write a NEW concise handoff for the next agent. Use the required JSON object. "
    "Reconstruct the current state from the latest turns first. An earlier handoff is "
    "background only. Never copy its paragraphs, long lists, logs, tables, or its JSON. "
    "Merge obsolete or repeated details into the latest verified state. Preserve the user's "
    "actual objective, corrections, prohibitions and constraints, key decisions, exact "
    "decisive numbers and their source paths, unresolved blockers, job IDs and concrete "
    "next steps. Distinguish observed results from plans. Use one short sentence per string, "
    "1 to 5 strings per field, at most 70 words each. Aim for 1200 to 2000 tokens TOTAL "
    "across all fields. Use file paths instead of reproducing file contents. Finish the JSON promptly.\n"
)


def writer_schema(original):
    """Request progress first, retaining every property and the validation contract."""
    schema = deepcopy(original)
    fields = schema.get('properties', {})
    if 'current_progress' in fields:
        order = dict.fromkeys(['current_progress', *schema.get('required', []), *fields])
        schema['properties'] = {k: fields[k] for k in order if k in fields}
    for field in fields.values():
        if (isinstance(field, dict) and field.get('type') == 'array'
                and isinstance(field.get('items'), dict) and field['items'].get('type') == 'string'):
            target = max(field.get('minItems', 0), 6)
            field['maxItems'] = min(field.get('maxItems', target), target)
    return schema


def writer_limit(contract):
    return min(WRITER_LIMIT, contract.get('max_summary_tokens') or WRITER_LIMIT)
