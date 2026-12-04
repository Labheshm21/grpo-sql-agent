import sqlite3

import pytest

from src.sandbox import (
    ExecutionResult,
    execute_sql_with_timeout,
    normalize_result_set,
    results_match,
)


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


def test_execute_select(employee_database):
    result = execute_sql_with_timeout(
        employee_database,
        """
        SELECT name
        FROM employees
        WHERE department = 'Engineering'
        """,
    )

    assert result.status == "success"
    assert result.columns == ["name"]
    assert result.rows == [("Alice",)]
    assert result.error is None


def test_database_is_read_only(employee_database):
    delete_result = execute_sql_with_timeout(
        employee_database,
        "DELETE FROM employees",
    )

    assert delete_result.status == "error"
    assert "readonly" in delete_result.error.lower()

    count_result = execute_sql_with_timeout(
        employee_database,
        "SELECT COUNT(*) FROM employees",
    )
    assert count_result.status == "success"
    assert count_result.rows == [(2,)]


def test_invalid_sql_returns_error(employee_database):
    result = execute_sql_with_timeout(
        employee_database,
        "SELECT missing_column FROM employees",
    )

    assert result.status == "error"
    assert "no such column" in result.error.lower()


def test_slow_query_times_out(employee_database):
    result = execute_sql_with_timeout(
        employee_database,
        """
        WITH RECURSIVE counter(value) AS (
            SELECT 1
            UNION ALL
            SELECT value + 1 FROM counter
        )
        SELECT MAX(value) FROM counter
        """,
        timeout=0.5,
    )

    assert result.status == "timeout"
    assert result.rows == []


def test_timeout_must_be_positive(employee_database):
    with pytest.raises(ValueError, match="greater than zero"):
        execute_sql_with_timeout(
            employee_database,
            "SELECT 1",
            timeout=0,
        )


def test_normalize_result_set_ignores_row_order_and_float_noise():
    first = [
        ("Bob", None, 2.0000004),
        ("Alice", 1, 1.0000004),
        ("Alice", 1, 1.0000004),
    ]
    second = [
        ("Alice", 1, 1.0000003),
        ("Bob", None, 2.0000003),
        ("Alice", 1, 1.0000003),
    ]

    assert normalize_result_set(first) == normalize_result_set(second)
    assert normalize_result_set(first) != normalize_result_set(second[:-1])


def test_results_match_requires_two_successful_equal_results():
    candidate = ExecutionResult(
        status="success",
        rows=[("Bob",), ("Alice",)],
        columns=["name"],
    )
    expected = ExecutionResult(
        status="success",
        rows=[("Alice",), ("Bob",)],
        columns=["name"],
    )
    failed = ExecutionResult(
        status="error",
        rows=[],
        columns=[],
        error="invalid SQL",
    )

    assert results_match(candidate, expected)
    assert not results_match(candidate, failed)
