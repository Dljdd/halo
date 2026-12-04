"""Deterministic fictional payout failures and a record-based invariant oracle."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from competition.ledgerpay.domain import Disposition, Evidence, Source


class Event(StrEnum):
    CONFIRM_DEPOSIT = "confirm_deposit"
    CONFIRM_CONVERSION = "confirm_conversion"
    REQUEST_PAYOUT = "request_payout"
    DRAIN_WORKER = "drain_worker"
    PROVIDER_ACCEPTS_REQUEST = "provider_accepts_request"
    ACCEPT_LOST_RESPONSE = "accept_lost_response"
    DELIVER_CALLBACK = "deliver_callback"
    ADVANCE_TIME = "advance_time"
    RESTART_WORKER = "restart_worker"
    RECONCILE = "reconcile"


class Bug(StrEnum):
    NONE = "none"
    DUPLICATE_CALLBACK = "duplicate_callback"
    AMBIGUOUS_RETRY = "ambiguous_retry"
    CRASH_RECOVERY = "crash_recovery"


@dataclass(frozen=True)
class ReplayResult:
    events: tuple[str, ...]
    evidence: tuple[Evidence, ...]
    disposition: Disposition
    queued_jobs: int


@dataclass
class _Payout:
    deposit: bool = False
    converted: bool = False
    intent: bool = False
    queue: list[str] = field(default_factory=list)
    current_key: str | None = None
    accepted: dict[str, str] = field(default_factory=dict)
    known_keys: set[str] = field(default_factory=set)
    callbacks: set[str] = field(default_factory=set)
    settled: bool = False
    timed_out: bool = False
    restarted: bool = False
    now: int = 0
    evidence: list[Evidence] = field(default_factory=list)

    def emit(self, kind: str, source: Source = Source.INTERNAL, **facts: str | int | bool) -> None:
        self.evidence.append(
            Evidence(
                evidence_id=f"chaos-{len(self.evidence) + 1:03d}",
                source=source,
                record_id="fictional-order-1",
                leg_id="fiat-payout",
                observed_at=self.now,
                facts={"kind": kind, **facts},
            )
        )

    def apply(self, event: Event, bug: Bug) -> None:
        self.now += 1
        match event:
            case Event.CONFIRM_DEPOSIT:
                if self.deposit:
                    raise ValueError("deposit already confirmed")
                self.deposit = True
                self.emit("deposit_confirmed", Source.CHAIN, amount_minor=10000)
            case Event.CONFIRM_CONVERSION:
                if not self.deposit or self.converted:
                    raise ValueError("conversion requires a deposited, unconverted order")
                self.converted = True
                self.emit("conversion_confirmed", Source.PROVIDER, amount_minor=10000)
            case Event.REQUEST_PAYOUT:
                if not self.converted or self.intent:
                    raise ValueError("payout requires conversion and no existing payout intent")
                self.intent = True
                self.queue.append("obligation-1")
                self.emit("intent_committed", obligation_id="obligation-1", amount_minor=10000)
            case Event.DRAIN_WORKER:
                if not self.intent:
                    raise ValueError("worker drain requires a payout intent")
                for key in self.queue:
                    self.current_key = key
                    self.emit("request_dispatched", idempotency_key=key, obligation_id="obligation-1")
                self.queue.clear()
                self.emit("worker_drained")
            case Event.PROVIDER_ACCEPTS_REQUEST | Event.ACCEPT_LOST_RESPONSE:
                if self.current_key is None:
                    raise ValueError("provider acceptance requires a dispatched request")
                key = self.current_key
                if key not in self.accepted:
                    self.accepted[key] = f"provider-operation-{len(self.accepted) + 1}"
                self.emit(
                    "provider_accepted",
                    Source.PROVIDER,
                    idempotency_key=key,
                    operation_id=self.accepted[key],
                    obligation_id="obligation-1",
                    amount_minor=10000,
                )
                if event == Event.PROVIDER_ACCEPTS_REQUEST:
                    self.known_keys.add(key)
                    self.emit("acceptance_response_received", idempotency_key=key)
                else:
                    self.emit("acceptance_response_lost", idempotency_key=key)
            case Event.DELIVER_CALLBACK:
                key = self.current_key
                if key not in self.accepted:
                    raise ValueError("callback requires an accepted request")
                operation = self.accepted[key]
                self.emit("provider_completed", Source.PROVIDER, operation_id=operation)
                self.emit("callback_received", Source.PROVIDER, operation_id=operation)
                if operation in self.callbacks:
                    if bug == Bug.DUPLICATE_CALLBACK:
                        self.queue.append(f"duplicate-{len(self.evidence)}")
                else:
                    self.callbacks.add(operation)
                    self.known_keys.add(key)
                    self.settled = True
                    self.emit("order_settled", operation_id=operation)
            case Event.ADVANCE_TIME:
                if self.current_key is None:
                    raise ValueError("timeout requires a dispatched request")
                self.now += 30
                self.timed_out = True
                self.emit("request_timeout", idempotency_key=self.current_key)
            case Event.RESTART_WORKER:
                if not self.intent:
                    raise ValueError("restart requires a payout intent")
                self.queue.clear()
                if self.current_key is None and bug != Bug.CRASH_RECOVERY:
                    self.queue.append("obligation-1")
                self.restarted = True
                self.emit("worker_restarted")
            case Event.RECONCILE:
                if not self.intent:
                    raise ValueError("reconciliation requires a payout intent")
                key = self.current_key
                if key is None:
                    if bug != Bug.CRASH_RECOVERY or not self.restarted:
                        if not self.queue:
                            self.queue.append("obligation-1")
                elif self.timed_out and key not in self.known_keys:
                    if bug == Bug.AMBIGUOUS_RETRY:
                        self.queue.append(f"retry-{len(self.evidence)}")
                    elif key in self.accepted:
                        self.known_keys.add(key)
                        self.emit(
                            "provider_status_checked",
                            Source.PROVIDER,
                            operation_id=self.accepted[key],
                            status="accepted",
                        )
                    elif not self.queue:
                        self.queue.append(key)
                self.emit("reconciliation_completed")


def run_sequence(events: Sequence[str], bug: str = "none") -> ReplayResult:
    """Replay at most twelve closed events; raise ValueError on impossible events."""
    if isinstance(events, (str, bytes)) or len(events) > 12:
        raise ValueError("events must be a sequence of at most twelve event names")
    variant = Bug(bug)
    parsed = tuple(Event(event) for event in events)
    payout = _Payout()
    for event in parsed:
        payout.apply(event, variant)
    disposition = Disposition.SETTLED if payout.settled else Disposition.IN_FLIGHT
    return ReplayResult(tuple(parsed), tuple(payout.evidence), disposition, len(payout.queue))


def find_violations(result: ReplayResult) -> tuple[str, ...]:
    """Check observed records independently of implementation state and bug selection."""
    violations: set[str] = set()
    accepted_operations: dict[str, set[str | int | bool]] = {}
    completed: set[str | int | bool] = set()
    has_intent = False
    has_dispatched_request = False
    recovery_checked = False
    for record in result.evidence:
        facts = record.facts
        match facts["kind"]:
            case "intent_committed":
                has_intent = True
            case "request_dispatched":
                has_dispatched_request = True
            case "provider_accepted":
                if record.source == Source.PROVIDER:
                    operations = accepted_operations.setdefault(str(facts["obligation_id"]), set())
                    operations.add(facts["operation_id"])
                    if len(operations) > 1:
                        violations.add("duplicate_payout")
            case "provider_completed":
                if record.source == Source.PROVIDER:
                    completed.add(facts["operation_id"])
            case "order_settled":
                if facts["operation_id"] not in completed:
                    violations.add("unsupported_settlement")
            case "reconciliation_completed":
                recovery_checked = True
            case "worker_drained":
                if has_intent and recovery_checked and not has_dispatched_request:
                    violations.add("abandoned_payout_intent")
    return tuple(sorted(violations))


def regression_report() -> dict:
    """Measure three seeded regression fixtures, not model training improvement."""
    prefix = ["confirm_deposit", "confirm_conversion", "request_payout"]
    sequences = {
        Bug.DUPLICATE_CALLBACK: prefix
        + [
            "drain_worker",
            "provider_accepts_request",
            "deliver_callback",
            "deliver_callback",
            "drain_worker",
            "provider_accepts_request",
        ],
        Bug.AMBIGUOUS_RETRY: prefix
        + [
            "drain_worker",
            "accept_lost_response",
            "advance_time",
            "reconcile",
            "drain_worker",
            "provider_accepts_request",
        ],
        Bug.CRASH_RECOVERY: prefix + ["restart_worker", "reconcile", "drain_worker"],
    }
    cases = [
        {
            "bug": bug.value,
            "events": events,
            "correct_violations": list(find_violations(run_sequence(events))),
            "buggy_violations": list(find_violations(run_sequence(events, bug))),
        }
        for bug, events in sequences.items()
    ]
    return {
        "purpose": "seeded_fixture_coverage_not_model_improvement",
        "cases": cases,
        "correct_false_positives": sum(bool(case["correct_violations"]) for case in cases),
        "seeded_bugs_detected": sum(bool(case["buggy_violations"]) for case in cases),
        "seeded_bugs_total": len(cases),
    }
