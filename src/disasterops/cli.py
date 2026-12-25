"""Command line entry point: ``disasterops <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import re
import secrets
import sys

from disasterops.config import PROJECT_ROOT, get_settings

SECRETS = ("DISASTEROPS_ANALYST_TOKEN", "DISASTEROPS_COMMANDER_TOKEN", "POSTGRES_PASSWORD")


def init(_args: argparse.Namespace) -> int:
    """Create access tokens and a database password in .env. Values that are already there stay."""
    path = PROJECT_ROOT / ".env"
    text = path.read_text("utf-8") if path.exists() else ""
    added = []
    for name in SECRETS:
        line = f"{name}={secrets.token_urlsafe(18)}"
        if re.search(rf"^{name}=[ \t]*\S", text, re.M):
            continue
        # The generated value holds only letters, digits, "-" and "_", so it is safe as a replacement.
        text, filled = re.subn(rf"^{name}=[ \t]*$", line, text, count=1, flags=re.M)
        if not filled:
            text += ("" if not text or text.endswith("\n") else "\n") + line + "\n"
        added.append(name)
    path.write_text(text, encoding="utf-8")
    print(f"Added {', '.join(added)} to {path}." if added else f"{path} is already complete.")
    return 0


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from disasterops.api.app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def run(args: argparse.Namespace) -> int:
    from disasterops.data.pack import list_scenarios
    from disasterops.schemas import Principal, Role
    from disasterops.service import RunService
    from disasterops.storage.db import Database

    known = [s["id"] for s in list_scenarios()]
    if args.incident not in known:
        hint = f"Choose one of: {', '.join(known)}." if known else "No drills are installed yet, see README.md."
        print(f"There is no incident called {args.incident!r}. {hint}", file=sys.stderr)
        return 2
    settings = get_settings()
    db = Database(settings.database_url)
    db.create_all()
    service = RunService(settings, db)
    run_id = service.start(
        args.incident, Principal(name="Command line", role=Role.ANALYST), tuple(args.without), wait=True
    )
    row = service.get(run_id)
    print(f"{run_id}: {row.status}")
    if row.error:
        print(row.error, file=sys.stderr)
        return 1
    if row.report and args.json:
        print(json.dumps(row.report, indent=2, ensure_ascii=False))
    elif row.report:
        print(f"\n{row.report['title']}, alert level {row.report['alert_level']}\n")
        for claim in row.report["claims"]:
            print(f"  {claim['id']:<4}{claim['status']:<12}{claim['text']}  {claim['evidence_ids']}")
        for conflict in row.report["conflicts"]:
            print(f"  {conflict['id']:<6}{conflict['severity']:<9}{conflict['summary']}")
        for refusal in row.report["refusals"]:
            print(f"  refused   {refusal['topic']}: {refusal['reason']}")
    service.close()
    return 0


def verify_audit(_args: argparse.Namespace) -> int:
    from disasterops.storage.audit import AuditLog
    from disasterops.storage.db import Database

    db = Database(get_settings().database_url)
    db.create_all()
    result = AuditLog(db).verify()
    print(json.dumps(result, indent=2))
    return 0 if result["intact"] else 1


def benchmark(args: argparse.Namespace) -> int:
    from disasterops.benchmark.runner import main as run_benchmark

    return run_benchmark(args.judge)


def main() -> None:
    parser = argparse.ArgumentParser(prog="disasterops", description="Decision support for flood response.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="create access tokens and a database password in .env").set_defaults(run=init)
    p = commands.add_parser("serve", help="start the API and the web interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=serve)
    p = commands.add_parser("run", help="run one incident and print the report")
    p.add_argument("incident")
    p.add_argument("--without", nargs="*", default=[], help="data streams to leave out")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=run)
    commands.add_parser("verify-audit", help="check the audit log for tampering").set_defaults(run=verify_audit)
    p = commands.add_parser("benchmark", help="run the 150-task benchmark")
    p.add_argument("--judge", action="store_true", help="also score reports with the configured language model")
    p.set_defaults(run=benchmark)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(args.run(args))


if __name__ == "__main__":
    main()
