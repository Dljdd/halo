"""Command line for the fictional LedgerPay competition environment."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path
from urllib.error import URLError

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.chaos import regression_report
from competition.ledgerpay.datasets import benchmark_scenarios, export_dataset, write_jsonl
from competition.ledgerpay.evaluation import evaluate_investigations
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.readiness import readiness_report
from competition.ledgerpay.rollouts import generate_rollouts
from competition.ledgerpay.whitecircle import check_readiness
from competition.ledgerpay.whitecircle_scoring import WhiteCircleScoringClient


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
    whitecircle = commands.add_parser("whitecircle", help="Configure or calibrate scoped trajectory policies")
    whitecircle.add_argument("operation", choices=("configure", "calibrate"))
    whitecircle.add_argument("--environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
    whitecircle.add_argument("--region", choices=("us", "eu"), default=os.environ.get("WHITECIRCLE_REGION"))
    whitecircle.add_argument("--request-limit", type=int, required=True)
    whitecircle.add_argument("--count", type=int, default=8, help="Maximum calibration fixtures")
    whitecircle.add_argument("--output", type=Path)
    for name in ("investigate", "evaluate", "rollouts"):
        command = commands.add_parser(name)
        if name != "rollouts":
            command.add_argument("--split", choices=("train", "eval"), default="eval")
            command.add_argument("--policy", choices=("rules", "model"), default="rules")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--count", type=int, default=24 if name == "evaluate" else 1)
        command.add_argument("--base-url", help="Chat-completions API base, including /v1 where required")
        command.add_argument("--model")
        command.add_argument("--api-key-env", default="", help="Secret variable name, never its value")
        command.add_argument("--request-limit", type=int, help="Explicit maximum API attempts across all model cases")
        command.add_argument("--max-output-tokens", type=int, default=768)
        command.add_argument(
            "--output", type=Path, required=name == "rollouts", help="JSON artifact, or rollout output directory"
        )
        if name == "rollouts":
            command.add_argument("--samples-per-case", type=int, default=3)
            command.add_argument("--temperature", type=float, default=0.7)
            command.add_argument("--whitecircle", action="store_true", help="Add White Circle trajectory rewards")
            command.add_argument("--whitecircle-request-limit", type=int)
            command.add_argument(
                "--whitecircle-region", choices=("us", "eu"), default=os.environ.get("WHITECIRCLE_REGION")
            )
            command.add_argument("--whitecircle-environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
    return parser


def _model_policy(args, parser) -> ChatPolicy:
    if not args.base_url or not args.model:
        parser.error("Model operations require --base-url and --model")
    if args.request_limit is None:
        parser.error("Model operations require an explicit --request-limit")
    return ChatPolicy(
        args.base_url,
        args.model,
        args.api_key_env,
        args.seed,
        request_limit=args.request_limit,
        max_output_tokens=args.max_output_tokens,
    )


def _configure_whitecircle(environment_id, region, request_limit):
    if not environment_id or region not in ("us", "eu") or request_limit is None:
        raise ValueError("White Circle requires environment ID, us/eu region and an explicit request limit")
    client = WhiteCircleScoringClient(
        os.environ.get("WHITECIRCLE_API_KEY", ""), region=region, request_limit=request_limit
    )
    return client, client.configure(environment_id)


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
        elif args.command == "whitecircle":
            if args.count < 1:
                parser.error("--count must be positive")
            client, binding = _configure_whitecircle(args.environment_id, args.region, args.request_limit)
            if args.operation == "configure":
                result = {"configuration": binding.summary(), "request_count": client.request_count}
            else:
                result = client.calibrate(binding, limit=args.count)
                result["configuration"] = binding.summary()
        elif args.command == "rollouts":
            policy = _model_policy(args, parser)
            scenarios = benchmark_scenarios(split="train", seed=args.seed, count=args.count)
            audit = None
            configuration = None
            configuration_requests = 0
            if args.whitecircle:
                client, binding = _configure_whitecircle(
                    args.whitecircle_environment_id, args.whitecircle_region, args.whitecircle_request_limit
                )
                audit = partial(client.score_messages, binding)
                configuration = binding.summary()
                configuration_requests = client.request_count
            result = generate_rollouts(
                scenarios,
                policy,
                samples_per_case=args.samples_per_case,
                seed=args.seed,
                temperature=args.temperature,
                audit=audit,
            )
            rows = result.pop("rows")
            args.output.mkdir(parents=True, exist_ok=True)
            result["rows_file"] = "offline-grpo.jsonl"
            result["rows_sha256"] = write_jsonl(args.output / "offline-grpo.jsonl", rows)
            result["configuration"] = configuration
            result["whitecircle_usage"] = {
                "request_count": client.request_count if args.whitecircle else 0,
                "configuration_requests": configuration_requests,
                "scoring_requests": client.request_count - configuration_requests if args.whitecircle else 0,
                "cost_usd": None,
            }
            (args.output / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        else:
            if args.count < 1:
                parser.error("--count must be positive")
            scenarios = benchmark_scenarios(split=args.split, seed=args.seed, count=args.count)
            if args.policy == "model":
                policy = _model_policy(args, parser)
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
        if args.command in {"investigate", "evaluate", "whitecircle"} and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        sys.stdout.write(encoded)
        if args.command == "whitecircle" and args.operation == "calibrate":
            return int(result["matched_count"] != result["fixture_count"])
        return 0
    except (ValueError, OSError, URLError) as exc:
        sys.stderr.write(f"LedgerPay command failed: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
