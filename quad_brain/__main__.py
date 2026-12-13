"""Offline entry point for the QUAD runtime."""

import argparse
import json

from .demo import run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run QUAD locally with deterministic workers."
    )
    parser.add_argument("action", choices=["demo"], nargs="?", default="demo")
    parser.add_argument(
        "--json", action="store_true", help="Include the ordered list of event types"
    )
    args = parser.parse_args()
    result = run()
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Loaded {result['domains']} domains in a temporary SQLite profile.")
    print(
        f"Reopened profile after 90 seconds of simulated time. Original lease: {result['original']}."
    )
    print(
        f"Replacement: {result['replacement']} | executions: {result['executions']} | p95: {result['result']} ms"
    )
    print(f"State after replay: {result['replay']}.")


if __name__ == "__main__":
    main()
