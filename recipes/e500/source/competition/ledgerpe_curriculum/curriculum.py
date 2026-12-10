"""Independent TRAIN-only worlds with explicitly selected correction targets."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass

from competition.ledgerpay.contrastive_curriculum import build_pairs, diagnose
from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import build_conversation, parse_action, serialize_action
from competition.ledgerpe_assisted.training import assisted_decision_rows, transform_trajectory
from competition.ledgerpe_evaluation.data import decode_scenario

PROTOTYPE_CELLS = (
    ("split_full", 1),
    ("split_partial", 2),
    ("split_full", 3),
    ("late_conflict", 3),
    ("mixed_blocked", 3),
    ("early_complete", 3),
    ("early_partial", 2),
    ("gas_initial", 3),
    ("gas_late", 2),
    ("gas_adequate", 1),
    ("principal_shortfall", 3),
)


@dataclass(frozen=True)
class Lesson:
    """A world plus runtime-reachable history that is never a positive target."""

    scenario: Scenario
    history: tuple[Lookup, ...] = ()
    group_id: str | None = None


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class _IDs:
    def __init__(self, seed, index):
        self.prefix = f"evidence-coverage-TRAIN-prototype:{seed}:{index}"
        self.position = 0

    def next(self):
        self.position += 1
        return hashlib.sha256(f"{self.prefix}:{self.position}".encode()).hexdigest()[:32]


def _world(seed, index, flow, mode, leg_count):
    """Derive expected values directly from latent atoms, independently of the teacher."""
    rng = random.Random(f"evidence-coverage-TRAIN:{seed}:{index}")
    ids = _IDs(seed, index)
    cutoff = 1_700_000_000 + rng.randrange(100_000)
    refs = {source: Lookup(source, ids.next()) for source in Source}
    affected = rng.randrange(leg_count)
    resources = mode.startswith("gas_") or mode == "principal_shortfall"
    split = mode in {"split_full", "split_partial"}
    rows, initial, legs, balances = [], [], [], []
    relevant = set()
    atoms = []
    kinds = {
        Flow.ONRAMP: ("deposit", "destination_transfer", "destination_transfer"),
        Flow.OFFRAMP: ("source_transfer", "payout", "payout"),
        Flow.SWAP: ("source_transfer", "destination_transfer", "destination_transfer"),
    }[flow]

    def emit(source, leg, facts, ordinal=0, *, disclosed=False, required=True):
        row = Evidence(
            ids.next(),
            source,
            refs[source].record_id,
            leg.leg_id,
            cutoff - 20 + ordinal,
            {"event_at": cutoff - 50 + ordinal, **facts},
        )
        rows.append(row)
        if disclosed:
            initial.append(row)
        if required:
            relevant.add(row.evidence_id)
        return row

    for position in range(leg_count):
        first, second = rng.sample(range(10_001, 900_000), 2)
        remaining = (
            rng.randrange(1, 30_000) if mode in {"split_partial", "early_partial"} and position == affected else 0
        )
        fee = rng.randrange(11, 5_000)
        net = first + second + remaining
        leg = Leg(ids.next(), kinds[position], net + fee, f"ASSET_{position % 2}", f"network_{position % 2}", fee)
        legs.append(leg)
        atoms.append((first, second, remaining))
        if resources:
            emit(Source.PROVIDER, leg, {"state": "not_submitted", "accepted": False, "final": False})
            continue
        if split:
            pieces = ((Source.PROVIDER, first), (Source.CHAIN, second))
        else:
            pieces = ((Source.PROVIDER, first), (Source.PROVIDER, second))
        for ordinal, (source, amount) in enumerate(pieces):
            facts = {
                "kind": "movement",
                "state": "settled",
                "final": True,
                "transfer_id": ids.next(),
                "amount_minor": amount,
                "asset": leg.asset,
                "network": leg.network,
            }
            if source == Source.CHAIN:
                facts.update(canonical=True, confirmations=9, required_confirmations=5)
            if mode == "mixed_blocked" and position == affected and ordinal == 1:
                facts["asset"] = "OTHER_ASSET"
            emit(source, leg, facts, ordinal)
        if mode not in {"late_conflict", "mixed_blocked"} or position != affected:
            balances.append(Settlement(leg.leg_id, first + second, remaining))
    if mode == "late_conflict":
        emit(
            Source.CHAIN,
            legs[affected],
            {
                "kind": "confirmation_snapshot",
                "state": "pending",
                "final": False,
                "canonical": False,
                "confirmations": 0,
                "required_confirmations": 5,
            },
            3,
        )
    if resources:
        leg = legs[affected]
        gas_needed = rng.randrange(9, 80)
        available = gas_needed if mode == "gas_adequate" else rng.randrange(gas_needed)
        principal = leg.amount_minor - 1 if mode == "principal_shortfall" else leg.amount_minor + rng.randrange(7, 500)
        emit(
            Source.WALLET,
            leg,
            {"principal_available_minor": principal, "gas_balance_minor": available, "gas_required_minor": gas_needed},
            disclosed=mode != "gas_late",
        )
        disposition = Disposition.IN_FLIGHT if mode in {"gas_initial", "gas_late"} else Disposition.UNRESOLVED
        action = NextAction.FUND_GAS if mode in {"gas_initial", "gas_late"} else NextAction.ESCALATE
    elif mode == "late_conflict":
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_CHAIN_FINALITY
    elif mode == "mixed_blocked":
        disposition = Disposition.UNRESOLVED
        action = NextAction.MATCH_DEPOSIT if flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY
    elif mode in {"split_partial", "early_partial"}:
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
    else:
        disposition, action = Disposition.SETTLED, NextAction.RECONCILE_STATUS
    # Remaining internal/wallet references cannot contradict provider/chain final-transfer proof.
    # Their presence alone never permits a terminal claim before authority records are read.
    emit(Source.INTERNAL, legs[0], {"order_status": "pending"}, required=False)
    external = [refs[Source.PROVIDER]]
    if split or mode == "late_conflict":
        external.append(refs[Source.CHAIN])
        if index % 2:
            external.reverse()
    if resources or mode in {"early_complete", "early_partial"}:
        external.append(refs[Source.WALLET])
    external.append(refs[Source.INTERNAL])
    case = Case(ids.next(), flow, cutoff, ids.next(), tuple(legs), tuple(initial), tuple(external), 2)
    return Scenario(
        "evidence_coverage_training",
        case,
        tuple(rows),
        Expected(disposition, frozenset({action}), frozenset(relevant), settlements=tuple(balances)),
    )


def build_prototype(seed: int) -> tuple[Lesson, ...]:
    """Return a small deterministic prototype, not a frozen production corpus or evaluation."""
    _need(type(seed) is int, "Prototype seed must be an exact integer")
    lessons = []
    for flow in Flow:
        for mode, legs in PROTOTYPE_CELLS:
            index = len(lessons)
            world = _world(seed, index, flow, mode, legs)
            lessons.append(Lesson(world))
            if mode in {"early_complete", "gas_initial"}:
                internal = next(x for x in world.case.visible_records if x.source == Source.INTERNAL)
                # These valid actions are context only. All resulting observations come from the real session.
                lessons.append(Lesson(world, (internal,)))
                phantom = Lookup(Source.INTERNAL, hashlib.sha256(f"unlisted:{seed}:{index}".encode()).hexdigest()[:32])
                lessons.append(Lesson(world, (phantom,)))
    return tuple(lessons)


def build_background(seed: int) -> tuple[Lesson, ...]:
    """Preserve every fresh paired intervention; no source rows or hard cases are filtered."""
    _need(type(seed) is int, "Background seed must be an exact integer")
    pairs = build_pairs(seed)
    _need(len(pairs) == 120, "Complete120-pair preservation background required")
    lessons = []
    groups = set()
    cases = set()
    for pair, metadata in pairs:
        identity = metadata["group_id"]
        _need(type(identity) is str and identity and identity not in groups, "Unique opaque pair group required")
        _need(
            len(pair) == 2 and metadata["case_ids"] == [world.case.case_id for world in pair],
            "Paired generator world identities differ",
        )
        groups.add(identity)
        for world in pair:
            _need(world.case.case_id not in cases, "Background case identity repeated")
            cases.add(world.case.case_id)
            lessons.append(Lesson(world, group_id=identity))
    return tuple(lessons)


def _batch_seed(root_seed: int, kind: str, index: int) -> int:
    raw = f"ledgerpe-e-preservation-mixture-v1:{root_seed}:{kind}:{index}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def build_mixture(root_seed: int) -> tuple[tuple[Lesson, ...], dict]:
    """Build the fixed16-coverage/3-preservation mixture after the caller approves a root seed."""
    _need(type(root_seed) is int, "Mixture root seed must be an exact integer")
    coverage_seeds = [_batch_seed(root_seed, "coverage", index) for index in range(16)]
    background_seeds = [_batch_seed(root_seed, "background", index) for index in range(3)]
    lessons = []
    for seed in coverage_seeds:
        lessons.extend(build_prototype(seed))
    for seed in background_seeds:
        lessons.extend(build_background(seed))
    groups = {}
    worlds = {}
    for lesson in lessons:
        identity = lesson.scenario.case.case_id
        raw = json.dumps(asdict(lesson.scenario), sort_keys=True, default=sorted).encode()
        _need(identity not in worlds or worlds[identity] == raw, "One world identity describes different cases")
        worlds[identity] = raw
        group = identity if lesson.group_id is None else lesson.group_id
        groups.setdefault(group, set()).add(identity)
    group_worlds = {key: sorted(value) for key, value in sorted(groups.items())}
    receipt = {
        "schema": 1,
        "generator_contract": "ledgerpe-e-preservation-mixture-v1",
        "root_seed": root_seed,
        "coverage_batch_seeds": coverage_seeds,
        "background_batch_seeds": background_seeds,
        "coverage_batches": 16,
        "background_batches": 3,
        "lesson_count": len(lessons),
        "world_count": len(worlds),
        "intervention_group_worlds": group_worlds,
        "intervention_group_worlds_sha256": hashlib.sha256(_canonical(group_worlds)).hexdigest(),
        "source_rows_read": 0,
        "model_or_provider_calls": 0,
        "evaluation_generated": False,
        "decision_rows_not_yet_expanded_or_split": True,
    }
    return tuple(lessons), receipt


def _next_lookup(case, observations):
    used = {x.lookup for x in observations}
    authority = [
        ref for ref in case.visible_records if ref.source in {Source.PROVIDER, Source.CHAIN} and ref not in used
    ]
    if authority:
        return authority[0]
    visible = case.initial_evidence + tuple(x for o in observations for x in o.evidence)
    not_submitted = any(x.facts.get("state") == "not_submitted" for x in visible)
    wallet_known = any("gas_balance_minor" in x.facts and "gas_required_minor" in x.facts for x in visible)
    if not_submitted and not wallet_known:
        return next((ref for ref in case.visible_records if ref.source == Source.WALLET and ref not in used), None)
    return None


def build_example(lesson: Lesson) -> dict:
    """Replay a visible-only teacher and emit selected last-assistant targets, retaining raw history."""
    _need(
        type(lesson.history) is tuple and len(lesson.history) <= 1,
        "At most one declared history-only lookup supported",
    )
    _need(
        all(isinstance(x, Lookup) and x.source == Source.INTERNAL for x in lesson.history),
        "Only irrelevant or unknown internal lookups may be excluded from supervision",
    )
    session = InvestigationSession(lesson.scenario)
    responses = []
    for lookup in lesson.history:
        _need(isinstance(lookup, Lookup), "History must contain reachable lookup actions only")
        responses.append(serialize_action(lookup))
        observation = session.lookup(lookup)
        _need(
            observation.error == "unknown_record"
            or all(set(row.facts) <= {"order_status", "event_at"} for row in observation.evidence),
            "Excluded history contains potentially decision-relevant evidence",
        )
    while session.lookup_count < session.case.lookup_budget:
        lookup = _next_lookup(session.case, session.observations)
        if lookup is None:
            break
        responses.append(serialize_action(lookup))
        session.lookup(lookup)
    visible = session.case.initial_evidence + tuple(x for o in session.observations for x in o.evidence)
    diagnosis = diagnose(session.case, visible)
    _need(
        isinstance(diagnosis, Diagnosis) and len(diagnosis.rationale) <= 160,
        "Compact complete teacher rationale required",
    )
    investigation = session.finish(diagnosis)
    score = score_investigation(lesson.scenario, investigation)
    _need(score.task_success, "Independent expected values/canonical witness disagree")
    responses.append(serialize_action(diagnosis))
    original = {"prompt": build_conversation(session.case, tuple(responses), session.observations)}
    assisted, audit = transform_trajectory(original)
    decisions = assisted_decision_rows(assisted)
    excluded = tuple(range(len(lesson.history)))
    selected = tuple(range(len(lesson.history), len(decisions)))
    _need(
        selected
        and all(
            isinstance(parse_action(decisions[i]["prompt"][-1]["content"]), (Lookup, Diagnosis)) for i in selected
        ),
        "At least one valid correction target required",
    )
    world = json.loads(json.dumps(asdict(lesson.scenario), sort_keys=True, default=sorted))
    group_id = session.case.case_id if lesson.group_id is None else lesson.group_id
    _need(type(group_id) is str and 0 < len(group_id) <= 128, "Bounded intervention group string required")
    return {
        "case_id": session.case.case_id,
        "world_id": session.case.case_id,
        "group_id": group_id,
        "world": world,
        "history_actions": [asdict(x) for x in lesson.history],
        "original": original,
        "assisted": assisted,
        "history_only_action_indices": excluded,
        "supervised_action_indices": selected,
        "supervised_rows": [decisions[i] for i in selected],
        "witness": asdict(investigation),
        "canonical_score": asdict(score),
        "transformation_audit": audit,
    }


def validate_example(example: dict) -> dict:
    """Rebuild session observations, teacher targets, selected rows and canonical grade; normalize nothing."""
    _need(type(example) is dict, "Expected a complete curriculum example")
    world = decode_scenario(example["world"])
    history = []
    for row in example["history_actions"]:
        _need(type(row) is dict and set(row) == {"source", "record_id"}, "History lookup fields differ")
        history.append(Lookup(Source(row["source"]), row["record_id"]))
    rebuilt = build_example(Lesson(world, tuple(history), example["group_id"]))
    _need(_canonical(rebuilt) == _canonical(example), "Curriculum witness, selected targets or raw bytes changed")
    return rebuilt


def coverage(examples, *, composition_signature=None) -> dict:
    """Validate and describe all worlds and targets; never silently drop a hard row."""
    examples = tuple(validate_example(example) for example in examples)
    counts = Counter()
    worlds = {}
    for example in examples:
        identity = example["world_id"]
        _need(
            identity not in worlds or _canonical(worlds[identity]) == _canonical(example["world"]),
            "One world/group identity cannot carry different underlying evidence",
        )
        worlds[identity] = example["world"]
        counts["lessons"] += 1
        counts["supervised_rows"] += len(example["supervised_rows"])
        counts["history_only_rows"] += len(example["history_only_action_indices"])
        counts["successful_canonical_witnesses"] += example["canonical_score"]["task_success"]
        for row in example["supervised_rows"]:
            target = row["prompt"][-1]["content"]
            counts["maximum_target_characters"] = max(counts["maximum_target_characters"], len(target))
            counts["maximum_prompt_characters"] = max(
                counts["maximum_prompt_characters"], sum(len(x["content"]) for x in row["prompt"][:-1])
            )
    result = {
        "prototype_only": True,
        "counts": dict(counts),
        "unique_worlds": len(worlds),
        "intervention_groups": len({example["group_id"] for example in examples}),
        "world_leg_counts": dict(Counter(len(world["case"]["legs"]) for world in worlds.values())),
        "tokenizer_or_native_proof_performed": False,
        "token_surrogate_scope": "Character lengths only; not a token-limit proof",
    }
    if composition_signature is not None:
        scenarios = [decode_scenario(world) for world in worlds.values()]
        signatures = [composition_signature(world.case, world.evidence_store) for world in scenarios]
        result["composition_signatures"] = dict(Counter(signatures))
    return result
