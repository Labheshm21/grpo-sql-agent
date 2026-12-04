from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

from src.sandbox import execute_sql_with_timeout


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPIDER_DIR = PROJECT_ROOT / "data" / "raw" / "spider"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def read_database_schema(database_path: Path) -> str:
    """Read CREATE TABLE statements from a SQLite database."""
    database_uri = database_path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(database_uri, uri=True)

    try:
        rows = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table'
              AND sql IS NOT NULL
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
    finally:
        connection.close()

    if not rows:
        raise ValueError(
            f"No tables were found in database: {database_path}"
        )

    statements = [
        statement.rstrip().rstrip(";") + ";"
        for (statement,) in rows
    ]
    return "\n\n".join(statements)


def prepare_split(
    spider_dir: Path,
    source_file: str,
    split_name: str,
    limit: int = 0,
    timeout: float = 2.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Validate and format one Spider dataset split."""
    if limit < 0:
        raise ValueError("limit cannot be negative")

    source_path = spider_dir / source_file

    if not source_path.exists():
        raise FileNotFoundError(
            f"Spider split was not found: {source_path}"
        )

    with source_path.open(encoding="utf-8") as file:
        raw_examples = json.load(file)

    indexed_examples = list(enumerate(raw_examples))
    random.Random(seed).shuffle(indexed_examples)

    schema_cache: dict[str, str] = {}
    processed_examples: list[dict[str, Any]] = []

    for original_index, example in indexed_examples:
        db_id = example["db_id"]
        question = example["question"].strip()
        ground_truth_sql = example["query"].strip()

        database_relative_path = (
            Path("database") / db_id / f"{db_id}.sqlite"
        )
        database_path = spider_dir / database_relative_path

        if not database_path.exists():
            raise FileNotFoundError(
                f"Database was not found: {database_path}"
            )

        execution = execute_sql_with_timeout(
            database_path,
            ground_truth_sql,
            timeout=timeout,
        )

        if execution.status != "success":
            print(
                f"Skipping {split_name} example {original_index}: "
                f"{execution.error}"
            )
            continue

        if db_id not in schema_cache:
            schema_cache[db_id] = read_database_schema(
                database_path
            )

        processed_examples.append(
            {
                "id": f"spider_{split_name}_{original_index}",
                "split": split_name,
                "db_id": db_id,
                "question": question,
                "schema": schema_cache[db_id],
                "database_relative_path": (
                    database_relative_path.as_posix()
                ),
                "ground_truth_sql": ground_truth_sql,
            }
        )

        if limit and len(processed_examples) >= limit:
            break

    return processed_examples


def write_jsonl(
    examples: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Write processed examples as newline-delimited JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False))
            file.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare executable Spider examples."
    )
    parser.add_argument(
        "--spider-dir",
        type=Path,
        default=DEFAULT_SPIDER_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=50,
        help="Number of valid training examples; 0 means all.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=50,
        help="Number of valid validation examples; 0 means all.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    training_examples = prepare_split(
        spider_dir=args.spider_dir,
        source_file="train_spider.json",
        split_name="train",
        limit=args.train_limit,
        timeout=args.timeout,
        seed=args.seed,
    )
    validation_examples = prepare_split(
        spider_dir=args.spider_dir,
        source_file="dev.json",
        split_name="validation",
        limit=args.validation_limit,
        timeout=args.timeout,
        seed=args.seed,
    )

    training_output = args.output_dir / "train.jsonl"
    validation_output = args.output_dir / "validation.jsonl"

    write_jsonl(training_examples, training_output)
    write_jsonl(validation_examples, validation_output)

    print(
        f"Wrote {len(training_examples)} examples to "
        f"{training_output}"
    )
    print(
        f"Wrote {len(validation_examples)} examples to "
        f"{validation_output}"
    )


if __name__ == "__main__":
    main()