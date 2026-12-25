"""Checks for the exercises: they say what is right, what is not, and what is still open."""

from collections.abc import Callable


def check_all(checks: dict[str, Callable[[], None]]) -> bool:
    """Run every check, print one line for each, and return True when all are right."""
    right = 0
    for name, check in checks.items():
        try:
            check()
        except NotImplementedError:
            print(f"  {name}: not done yet")
        except AssertionError as problem:
            print(f"  {name}: not right yet. {problem}")
        else:
            right += 1
            print(f"  {name}: correct")
    print(f"{right} of {len(checks)} exercises are correct")
    return right == len(checks)
