import sqlite3

import pytest

from src.sandbox import execute_query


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
    rows = execute_query(
        employee_database,
        """
        SELECT name
        FROM employees
        WHERE department = 'Engineering'
        """,
    )

    assert rows == [("Alice",)]


def test_database_is_read_only(employee_database):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        execute_query(employee_database, "DELETE FROM employees")

    assert execute_query(
        employee_database,
        "SELECT COUNT(*) FROM employees",
    ) == [(2,)]