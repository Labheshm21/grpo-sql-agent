import json
import sqlite3

from data.prepare_dataset import (
    prepare_split,
    read_database_schema,
    write_jsonl,
)


def create_fake_spider_dataset(tmp_path):
    spider_dir = tmp_path / "spider"
    database_dir = spider_dir / "database" / "company"
    database_dir.mkdir(parents=True)

    database_path = database_dir / "company.sqlite"
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE employees (
            name TEXT,
            department TEXT
        )
        """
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

    examples = [
        {
            "db_id": "company",
            "question": "Who works in Engineering?",
            "query": (
                "SELECT name FROM employees "
                "WHERE department = 'Engineering'"
            ),
        },
        {
            "db_id": "company",
            "question": "This example has broken SQL.",
            "query": "SELECT missing_column FROM employees",
        },
    ]

    with (spider_dir / "train_spider.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(examples, file)

    return spider_dir, database_path


def test_read_database_schema(tmp_path):
    _, database_path = create_fake_spider_dataset(tmp_path)

    schema = read_database_schema(database_path)

    assert "CREATE TABLE employees" in schema
    assert "name TEXT" in schema
    assert "department TEXT" in schema


def test_prepare_split_keeps_only_executable_examples(tmp_path):
    spider_dir, _ = create_fake_spider_dataset(tmp_path)

    examples = prepare_split(
        spider_dir=spider_dir,
        source_file="train_spider.json",
        split_name="train",
        limit=0,
    )

    assert len(examples) == 1

    example = examples[0]
    assert example["id"] == "spider_train_0"
    assert example["db_id"] == "company"
    assert example["question"] == "Who works in Engineering?"
    assert (
        example["database_relative_path"]
        == "database/company/company.sqlite"
    )
    assert "CREATE TABLE employees" in example["schema"]


def test_write_jsonl(tmp_path):
    output_path = tmp_path / "processed" / "train.jsonl"
    examples = [
        {
            "id": "example_1",
            "question": "Who works in Engineering?",
        }
    ]

    write_jsonl(examples, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 1
    assert json.loads(lines[0]) == examples[0]