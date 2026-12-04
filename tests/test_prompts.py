
import pytest

from src.prompts import build_messages


def example():
    return {
        "question": "Who works in Engineering?",
        "schema": """
            CREATE TABLE employees (
                name TEXT,
                department TEXT
            );
        """,
        "ground_truth_sql": (
            "SELECT name FROM employees "
            "WHERE department = 'Engineering'"
        ),
    }


def test_build_messages_creates_system_and_user_messages():
    messages = build_messages(example())

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_prompt_contains_question_schema_and_format():
    messages = build_messages(example())

    system_prompt = messages[0]["content"]
    user_prompt = messages[1]["content"]

    assert "<think>...</think>" in system_prompt
    assert "```sql ... ```" in system_prompt
    assert "read-only SQLite query" in system_prompt

    assert "Who works in Engineering?" in user_prompt
    assert "CREATE TABLE employees" in user_prompt
    assert "department TEXT" in user_prompt


def test_prompt_does_not_reveal_ground_truth_sql():
    messages = build_messages(example())

    combined_prompt = "\n".join(
        message["content"] for message in messages
    )

    assert example()["ground_truth_sql"] not in combined_prompt


@pytest.mark.parametrize(
    "invalid_example, expected_error",
    [
        (
            {"schema": "CREATE TABLE employees (name TEXT);"},
            "question",
        ),
        (
            {"question": "Who works here?"},
            "schema",
        ),
        (
            {"question": "", "schema": ""},
            "question",
        ),
    ],
)
def test_build_messages_requires_question_and_schema(
    invalid_example,
    expected_error,
):
    with pytest.raises(ValueError, match=expected_error):
        build_messages(invalid_example)