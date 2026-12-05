"""Command line for the fictional LedgerPay competition environment."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.error import URLError

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.chaos import regression_report
from competition.ledgerpay.datasets import benchmark_scenarios, export_dataset
from competition.ledgerpay.evaluation import evaluate_investigations
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.readiness import readiness_report
from competition.ledgerpay.whitecircle import check_readiness


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report credential presence without values")
    doctor.add_argument("--check-whitecircle", action="store_true", help="Check read-only White Circle API access")
    doctor.add_argument(
        "--whitecircle-environment-id",
        default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"),
        help="White Circle environment identifier; defaults to WHITECIRCLE_ENVIRONMENT_ID",
    )
    commands.add_parser("chaos", help="Replay seeded payment defects and a correct implementation")
    export = commands.add_parser("export", help="Write fictional SFT demonstrations and evaluation cases")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--count", type=int, default=120)
    export.add_argument("--seed", type=int, default=0)
    for name in ("investigate", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--split", choices=("train", "eval"), default="eval")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--count", type=int, default=24 if name == "evaluate" else 1)
        command.add_argument("--policy", choices=("rules", "model"), default="rules")
        command.add_argument("--base-url", help="Chat-completions API base, including /v1 where required")
        command.add_argument("--model")
        command.add_argument("--api-key-env", default="", help="Secret variable name, never its value")
        command.add_argument("--request-limit", type=int, help="Explicit maximum API attempts across all model cases")
        command.add_argument("--max-output-tokens", type=int, default=768)
        command.add_argument("--output", type=Path, help="Also write the complete JSON result and request traces here")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            result = readiness_report()
            if args.check_whitecircle:
                result["whitecircle"] = asdict(
                    check_readiness(
                        os.environ.get("WHITECIRCLE_API_KEY", ""),
                        args.whitecircle_environment_id,
                        region=os.environ.get("WHITECIRCLE_REGION"),
                    )
                )
        elif args.command == "chaos":
            result = regression_report()
        elif args.command == "export":
            result = export_dataset(args.output, args.count, args.seed)
        else:
            if args.count < 1:
                parser.error("--count must be positive")
            scenarios = benchmark_scenarios(split=args.split, seed=args.seed, count=args.count)
            if args.policy == "model":
                if not args.base_url or not args.model:
                    parser.error("--policy model requires --base-url and --model")
                if args.request_limit is None:
                    parser.error("--policy model requires an explicit --request-limit")
                policy = ChatPolicy(
                    args.base_url,
                    args.model,
                    args.api_key_env,
                    args.seed,
                    request_limit=args.request_limit,
                    max_output_tokens=args.max_output_tokens,
                )
                result = evaluate_model(scenarios, policy)
                result.update({"split": args.split, "seed": args.seed})
            else:
                investigations = tuple(investigate(InvestigationSession(scenario)) for scenario in scenarios)
                if args.command == "evaluate":
                    result = evaluate_investigations(scenarios, investigations, policy=args.policy)
                    result.update({"split": args.split, "seed": args.seed})
                else:
                    result = {
                        "policy": args.policy,
                        "investigations": [asdict(row) for row in investigations],
                    }
        encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.command in {"investigate", "evaluate"} and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        sys.stdout.write(encoded)
        return 0
    except (ValueError, OSError, URLError) as exc:
        sys.stderr.write(f"LedgerPay command failed: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
