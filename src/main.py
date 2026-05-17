"""
Main typer app for ConvFinQA
"""

import typer
from rich import print as rich_print
from src.data.loader import load_dataset, get_record_by_id
from src.agent.agent import run_agent

app = typer.Typer(
    name="main",
    help="Conversational Financial QA Agent",
    add_completion=True,
    no_args_is_help=True,
)

# Load dataset once at startup — not on every question
RECORDS = load_dataset("data/convfinqa_dataset.json",split="dev")


@app.command()
def chat(
    record_id: str = typer.Argument(..., help="ID of the record to chat about"),
) -> None:
    """Ask conversational questions about a specific financial record."""

    # Find the record
    record = get_record_by_id(RECORDS, record_id)
    if not record:
        rich_print(f"[red]Record '{record_id}' not found.[/red]")
        raise typer.Exit(1)

    rich_print(f"[green]Loaded record: {record_id}[/green]")
    rich_print(f"[dim]Type 'exit' or 'quit' to end the conversation[/dim]\n")

    history = []
    while True:
        message = input(">>> ")

        if message.strip().lower() in {"exit", "quit"}:
            break

        if not message.strip():
            continue

        # Run agent with question, history and record context
        response = run_agent(
            question=message,
            history=history,
            context=record["context"]
        )

        rich_print(f"[blue][bold]assistant:[/bold] {response}[/blue]")

        # Update history for multi-hop reasoning
        history.append({
            "question": message,
            "answer": response
        })


@app.command()
def myfunc() -> None:
    """My hello world function"""
    rich_print("Hello World")


if __name__ == "__main__":
    app()