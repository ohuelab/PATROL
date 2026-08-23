#!/usr/bin/env python
"""Entry point for the PATROL pipeline.

Usage:
    python run.py config.yaml
    python run.py config.yaml --set max_cycles=5
    python run.py config.yaml --set acquisition.batch_size=20 oracle.queue_dir=/tmp/q
"""
from __future__ import annotations

import argparse
import logging
import sys


def _parse_overrides(items: list[str]) -> dict:
    """Parse ``key.path=value`` pairs into a nested dict (literal-eval-aware)."""
    import ast

    result: dict = {}
    for item in items:
        if "=" not in item:
            print(f"[run.py] invalid override (expected key=value): {item}", file=sys.stderr)
            sys.exit(1)
        key_path, _, raw_val = item.partition("=")
        try:
            val = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            val = raw_val
        keys = key_path.split(".")
        d = result
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PATROL pipeline.")
    parser.add_argument("config", help="Path to a PATROL YAML config")
    parser.add_argument(
        "--set", metavar="KEY=VALUE", nargs="*", default=[],
        help="Override config values, e.g. --set max_cycles=5",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    overrides = _parse_overrides(args.set) if args.set else None
    if overrides:
        logging.info("overrides: %s", overrides)

    from patrol.pipeline import run_from_config
    run_from_config(args.config, overrides=overrides)


if __name__ == "__main__":
    main()
