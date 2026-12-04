from __future__ import annotations

from collections.abc import Mapping


SYSTEM_PROMPT = """
You are a SQL reasoning assistant.

Generate one read-only SQLite query that answers the user's question.

Your response must contain:
1. A non-empty <think>...</think> section.
2. Exactly one ```sql ... ``` code block.
3. No text outside those sections.

Never use INSERT, UPDATE, DELETE, DROP, ALTER, or CREATE.
""".strip()


def build_messages(
    example: Mapping[str, object],
) -> list[dict[str, str]]:
    """Build Qwen chat messages without revealing the correct SQL."""
    question = str(example.get("question", "")).strip()
    schema = str(example.get("schema", "")).strip()

    if not question:
        raise ValueError("example must contain a question")

    if not schema:
        raise ValueError("example must contain a schema")

    user_prompt = f"""
Database schema:

```sql
{schema}

Question:

{question}
""".strip()
    return [
    {
        "role": "system",
        "content": SYSTEM_PROMPT,
    },
    {
        "role": "user",
        "content": user_prompt,
    },
]