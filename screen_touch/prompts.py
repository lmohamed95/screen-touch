"""Small terminal questions."""

from __future__ import annotations

from collections.abc import Callable


def ask_choice(
    title: str,
    labels: list[str],
    default: int = 0,
    ask: Callable[[str], str] = input,
) -> int:
    """Shows a numbered list and returns the chosen position."""
    print(title)
    for i, label in enumerate(labels):
        print(f"  {i}: {label}")
    while True:
        try:
            answer = ask(f"Which one? [{default}]: ").strip()
        except EOFError:
            return default
        if not answer:
            return default
        if answer.isdigit() and int(answer) < len(labels):
            return int(answer)
        print(f"Type a number from 0 to {len(labels) - 1}.")


def ask_yes_no(question: str, default: bool, ask: Callable[[str], str] = input) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        try:
            answer = ask(f"{question} [{hint}]: ").strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Type y or n.")
