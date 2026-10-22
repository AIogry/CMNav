"""Explicit entry point for the separate research data protocol."""
import argparse
from pathlib import Path

from .common import load_config_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "collect"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        if name == "collect":
            command.add_argument("--plan", required=True, type=Path)
    for name in ("audit", "tasks"):
        command = sub.add_parser(name)
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("replay")
    command.add_argument("--suite", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        from .collector import create_plan
        print(create_plan(load_config_file(args.config)))
    elif args.command == "collect":
        from .collector import collect
        collect(load_config_file(args.config), args.plan)
    elif args.command == "audit":
        from .audit import audit_run
        print(audit_run(args.run, args.output))
    elif args.command == "tasks":
        from .tasks import create_tasks
        print(create_tasks(args.run, args.output))
    elif args.command == "replay":
        from .tasks import replay_tasks
        print(replay_tasks(args.suite, args.output))


if __name__ == "__main__":
    main()
