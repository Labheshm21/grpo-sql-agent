from __future__ import annotations

import multiprocessing as mp
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    rows: list[tuple[Any, ...]]
    columns: list[str]
    error: str | None = None


def _execute_worker(database_path: str, query: str, result_pipe: Any) -> None:
    database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"

    try:
        connection = sqlite3.connect(database_uri, uri=True)
        try:
            connection.execute("PRAGMA query_only = ON")
            cursor = connection.execute(query)
            columns = [column[0] for column in (cursor.description or [])]
            result_pipe.send(("success", cursor.fetchall(), columns, None))
        finally:
            connection.close()
    except Exception as exc:
        result_pipe.send(("error", [], [], f"{type(exc).__name__}: {exc}"))
    finally:
        result_pipe.close()


def execute_sql_with_timeout(
    database_path: str | Path,
    query: str,
    timeout: float = 2.0,
) -> ExecutionResult:
    """Execute one statement in a read-only worker process."""
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")

    context = mp.get_context("spawn")
    receive_pipe, send_pipe = context.Pipe(duplex=False)
    worker = context.Process(
        target=_execute_worker,
        args=(str(database_path), query, send_pipe),
    )
    worker.start()
    send_pipe.close()

    try:
        if receive_pipe.poll(timeout):
            try:
                status, rows, columns, error = receive_pipe.recv()
            except EOFError:
                return ExecutionResult(
                    status="error",
                    rows=[],
                    columns=[],
                    error="SQL worker exited without returning a result",
                )

            worker.join()
            return ExecutionResult(status, rows, columns, error)

        if worker.is_alive():
            worker.terminate()
            worker.join()
            return ExecutionResult(
                status="timeout",
                rows=[],
                columns=[],
                error=f"Query exceeded {timeout} seconds",
            )

        worker.join()
        return ExecutionResult(
            status="error",
            rows=[],
            columns=[],
            error=f"SQL worker exited with code {worker.exitcode}",
        )
    finally:
        receive_pipe.close()
        if worker.is_alive():
            worker.kill()
            worker.join()


def normalize_result_set(
    rows: list[tuple[Any, ...]],
    float_precision: int = 6,
) -> tuple[tuple[Any, ...], ...]:
    """Normalize row order and small floating-point differences."""
    normalized_rows = [
        tuple(
            round(value, float_precision) if isinstance(value, float) else value
            for value in row
        )
        for row in rows
    ]
    return tuple(sorted(normalized_rows, key=repr))


def results_match(candidate: ExecutionResult, expected: ExecutionResult) -> bool:
    """Return true only when two successful executions have equal rows."""
    if candidate.status != "success" or expected.status != "success":
        return False

    return normalize_result_set(candidate.rows) == normalize_result_set(expected.rows)
