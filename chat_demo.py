"""Three-turn streaming demonstration for the Midstone shared LLM client.

Run with ``python chat_demo.py`` after configuring .env, installing the selected
Ollama model, and setting DATABASE_URL to the supplied Midstone 2 database.
"""
from __future__ import annotations

import os
from decimal import Decimal
from typing import Any

from sqlalchemy import create_engine, event, text

from src.llm_client import Conversation, LLMClient, RunLog, tool_spec

LOG = "run_log.jsonl"


def _create_database_engine(database_url: str):
    """Create an engine that enforces SQLite foreign keys on every connection."""
    engine = create_engine(database_url)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def get_revenue(country: str, year: int) -> Decimal | int | float:
    """Return SUM(orders.total_amount) for a customer's country and calendar year.

    The Midstone 2 data dictionary defines revenue as orders.total_amount; dates
    are stored as ISO YYYY-MM-DD strings. Cancelled orders total zero by design.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure it to point at the supplied, "
            "cleaned Midstone 2 database before asking revenue questions."
        )
    query = text(
        "SELECT ROUND(COALESCE(SUM(o.total_amount), 0), 2) "
        "FROM orders AS o "
        "JOIN customers AS c ON c.customer_id = o.customer_id "
        "WHERE LOWER(TRIM(c.country)) = LOWER(:country) "
        "AND o.order_date >= :start_date AND o.order_date < :end_date"
    )
    engine = _create_database_engine(database_url)
    try:
        with engine.connect() as connection:
            result: Any = connection.execute(
                query,
                {
                    "country": country.strip(),
                    "start_date": f"{int(year):04d}-01-01",
                    "end_date": f"{int(year) + 1:04d}-01-01",
                },
            ).scalar_one()
            return result
    finally:
        engine.dispose()


TOOLS = [
    tool_spec(
        "get_revenue",
        "Return actual revenue in USD for one country and calendar year from the sales database.",
        {
            "country": {"type": "string", "description": "Country name, e.g. Germany"},
            "year": {"type": "integer", "description": "Four-digit year, e.g. 2024"},
        },
        ["country", "year"],
    )
]

TURNS = [
    "Hi, what can you do?",
    "What was our revenue from Germany in 2024?",
    "And how does that compare with what I asked first?",
]


def main() -> None:
    conversation = Conversation(
        LLMClient(log=RunLog(LOG)),
        system=(
            "You are the Kaveri Exports sales assistant. Be concise and use the supplied "
            "database tool for revenue. Never invent figures. The first user question asks "
            "about your capabilities, not a revenue amount; explain that if asked to compare "
            "with the first question."
        ),
        tools=TOOLS,
        functions={"get_revenue": get_revenue},
        conversation_id="c1",
    )
    for turn, question in enumerate(TURNS, start=1):
        print(f"\nYOU: {question}\nAI:  ", end="", flush=True)
        try:
            conversation.ask(
                question,
                on_token=lambda token: print(token, end="", flush=True),
                allow_tools=(turn == 2),
            )
        except Exception as error:
            print(f"\nDemo stopped on turn {turn}: {type(error).__name__}: {error}")
            raise
        print()
    print(f"\nAppended run events to {LOG}")


if __name__ == "__main__":
    main()
