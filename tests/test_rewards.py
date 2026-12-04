import sqlite3

import pytest

from src.rewards import (
    extract_sql,
    format_reward_func,
    score_completion,
)
from src.sandbox import execute_sql_with_timeout


@pytest.fixture
def employee_database(tmp_path):
    database_path = tmp_path / "employees.sqlite"

    connection = sqlite3.connect(database_path)
    connection.execute(
        "CREATE TABLE employees (name TEXT, department TEXT)"
    )
    connection.executemany(
        "INSERT INTO employees VALUES (?, ?)",
        [
            ("Alice", "Engineering"),
            ("Bob", "Sales"),
        ],
    )
    connection.commit()
    connection.close()

    return database_path


def completion(sql: str) -> str:
    return f"""
<think>
I will answer the question using the provided database.
</think>

```sql
{sql}
```
"""


def test_extract_sql():
    assert extract_sql(
        completion("SELECT name FROM employees;")
    ) == "SELECT name FROM employees;"


@pytest.mark.parametrize(
    "malformed_completion",
    [
        "SELECT name FROM employees",
        "```sql\nSELECT name FROM employees\n```",
        "<think>Reasoning only</think>",
        "<think></think>\n```sql\nSELECT 1\n```",
    ],
)
def test_extract_sql_rejects_malformed_output(malformed_completion):
    assert extract_sql(malformed_completion) is None


def test_format_reward_func():
    rewards = format_reward_func(
        [
            completion("SELECT 1"),
            "SELECT 1",
        ]
    )

    assert rewards == [0.5, 0.0]


def test_correct_sql_receives_full_reward(employee_database):
    reward = score_completion(
        completion(
            """
            SELECT name
            FROM employees
            WHERE department = 'Engineering'
            """
        ),
        ground_truth_sql="""
            SELECT name
            FROM employees
            WHERE department = 'Engineering'
        """,
        database_path=employee_database,
    )

    assert reward.format_reward == 0.5
    assert reward.execution_reward == 0.5
    assert reward.correctness_reward == 2.0
    assert reward.total == 3.0


def test_equivalent_result_receives_full_reward(employee_database):
    reward = score_completion(
        completion(
            "SELECT name FROM employees ORDER BY name DESC"
        ),
        ground_truth_sql="SELECT name FROM employees ORDER BY name ASC",
        database_path=employee_database,
    )

    assert reward.total == 3.0


def test_wrong_answer_receives_no_correctness_reward(
    employee_database,
):
    reward = score_completion(
        completion(
            """
            SELECT name
            FROM employees
            WHERE department = 'Sales'
            """
        ),
        ground_truth_sql="""
            SELECT name
            FROM employees
            WHERE department = 'Engineering'
        """,
        database_path=employee_database,
    )

    assert reward.format_reward == 0.5
    assert reward.execution_reward == 0.5
    assert reward.correctness_reward == 0.0
    assert reward.total == 1.0


def test_invalid_sql_only_receives_format_reward(employee_database):
    reward = score_completion(
        completion("SELECT missing_column FROM employees"),
        ground_truth_sql="SELECT name FROM employees",
        database_path=employee_database,
    )

    assert reward.total == 0.5


def test_timeout_only_receives_format_reward(employee_database):
    reward = score_completion(
        completion(
            """
            WITH RECURSIVE counter(value) AS (
                SELECT 1
                UNION ALL
                SELECT value + 1 FROM counter
            )
            SELECT MAX(value) FROM counter
            """
        ),
        ground_truth_sql="SELECT name FROM employees",
        database_path=employee_database,
        timeout=0.5,
    )

    assert reward.total == 0.5


def test_destructive_sql_is_not_executed(employee_database):
    reward = score_completion(
        completion("DELETE FROM employees"),
        ground_truth_sql="SELECT name FROM employees",
        database_path=employee_database,
    )

    assert reward.total == 0.5

    count_result = execute_sql_with_timeout(
        employee_database,
        "SELECT COUNT(*) FROM employees",
    )
    assert count_result.rows == [(2,)]


def test_invalid_ground_truth_raises_error(employee_database):
    with pytest.raises(ValueError, match="Ground-truth SQL failed"):
        score_completion(
            completion("SELECT name FROM employees"),
            ground_truth_sql="SELECT missing_column FROM employees",
            database_path=employee_database,
        )