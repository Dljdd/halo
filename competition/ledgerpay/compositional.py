"""Evaluator-only causal compositions; never import these cases into training export."""

import random
from collections import Counter
from dataclasses import dataclass

from .domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Investigation,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from .evaluation import score_investigation
from .investigation import InvestigationSession

SEEDS = (71001, 71002, 71003)
FAMILIES = ("c01", "c02", "c03", "c04")
CASES_PER_SEED = 24


@dataclass(frozen=True)
class _Composition:
    scenario: Scenario
    pair: str
    variant: int


class _Builder:
    def __init__(self, seed: int, family: str, pair: int, variant: int) -> None:
        self.rng = random.Random(f"ledgerpay-final-composition-v1:ids:{seed}:{family}:{pair}:{variant}")
        self.case_id, self.order_id = self.identifier(), self.identifier()
        self.as_of = 1_900_000_000 + seed * 10 + pair
        self.records = {source: self.identifier() for source in Source}
        self.store: list[Evidence] = []

    def identifier(self) -> str:
        return f"{self.rng.getrandbits(128):032x}"

    def evidence(self, source: Source, leg: Leg, offset: int, **facts: str | int | bool) -> Evidence:
        item = Evidence(self.identifier(), source, self.records[source], leg.leg_id, self.as_of + offset, facts)
        self.store.append(item)
        return item

    def finish(
        self,
        family: str,
        flow: Flow,
        legs: tuple[Leg, ...],
        disposition: Disposition,
        action: NextAction,
        required: tuple[Evidence, ...],
        settlements: tuple[Settlement, ...],
    ) -> Scenario:
        initial = self.evidence(Source.INTERNAL, legs[0], -100, order_status="pending")
        # Neither later outcomes nor records attributed outside the case can become observations.
        self.evidence(
            Source.PROVIDER,
            legs[0],
            90,
            state="settled",
            final=True,
            amount_minor=legs[0].net_amount_minor,
            asset=legs[0].asset,
            network=legs[0].network,
        )
        outsider = Leg(self.identifier(), "payout", 100, "USD_STABLE_A", "network_a")
        self.evidence(
            Source.PROVIDER,
            outsider,
            -1,
            state="settled",
            final=True,
            amount_minor=100,
            asset=outsider.asset,
            network=outsider.network,
        )
        visible = [Lookup(source, record) for source, record in self.records.items()]
        self.rng.shuffle(visible)
        self.rng.shuffle(self.store)
        return Scenario(
            family,
            Case(self.case_id, flow, self.as_of, self.order_id, legs, (initial,), tuple(visible)),
            tuple(self.store),
            Expected(
                disposition,
                frozenset({action}),
                frozenset(item.evidence_id for item in required),
                settlements=settlements,
            ),
        )


def _proof(builder: _Builder, source: Source, leg: Leg, offset: int, **facts) -> Evidence:
    return builder.evidence(
        source,
        leg,
        offset,
        state="settled",
        final=True,
        transfer_id=builder.identifier(),
        amount_minor=leg.net_amount_minor,
        asset=leg.asset,
        network=leg.network,
        **facts,
    )


def _legs(builder: _Builder, parameters: random.Random, kinds: tuple[str, ...]) -> tuple[Leg, ...]:
    return tuple(
        Leg(
            builder.identifier(),
            kind,
            parameters.randrange(100, 50_000) + (fee := parameters.randrange(1, 100)),
            f"USD_STABLE_{'AB'[index]}",
            f"network_{'ab'[index]}",
            fee,
        )
        for index, kind in enumerate(kinds)
    )


def _replayed_payout(builder: _Builder, parameters: random.Random, pair: int, variant: int) -> Scenario:
    del pair
    net = parameters.randrange(100, 30_000) * 2
    fee = parameters.randrange(1, 100)
    leg = Leg(builder.identifier(), "payout", net + fee, "USD_STABLE_A", "network_a", fee)
    identity = builder.identifier()
    facts = {
        "state": "settled",
        "final": True,
        "transfer_id": identity,
        "amount_minor": net // 2,
        "asset": leg.asset,
        "network": leg.network,
    }
    first = builder.evidence(Source.PROVIDER, leg, -30, **facts)
    second = builder.evidence(
        Source.CHAIN,
        leg,
        -10,
        **{
            **facts,
            "transfer_id": builder.identifier() if variant else identity,
            "canonical": True,
            "confirmations": 12,
            "required_confirmations": 12,
        },
    )
    confirmed = net if variant else net // 2
    return builder.finish(
        "c01",
        Flow.OFFRAMP,
        (leg,),
        Disposition.SETTLED if variant else Disposition.IN_FLIGHT,
        NextAction.RECONCILE_STATUS if variant else NextAction.MONITOR_DESTINATION,
        (first, second),
        (Settlement(leg.leg_id, confirmed, net - confirmed),),
    )


def _terminal_history(builder: _Builder, parameters: random.Random, pair: int, variant: int) -> Scenario:
    legs = _legs(builder, parameters, ("source_transfer", "destination_transfer"))
    affected = pair % 2
    proofs = tuple(
        _proof(builder, Source.PROVIDER, leg, -30, kind="status_snapshot", event_at=builder.as_of - 40) for leg in legs
    )
    pending = builder.evidence(
        Source.PROVIDER,
        legs[affected],
        -2,
        state="pending",
        final=False,
        kind="webhook",
        event_at=builder.as_of - (20 if variant else 60),
    )
    supported = (legs[1 - affected],) if variant else legs
    return builder.finish(
        "c02",
        Flow.SWAP,
        legs,
        Disposition.UNRESOLVED if variant else Disposition.SETTLED,
        NextAction.VERIFY_PROVIDER_HISTORY if variant else NextAction.RECONCILE_STATUS,
        (*proofs, pending),
        tuple(Settlement(leg.leg_id, leg.net_amount_minor, 0) for leg in supported),
    )


def _network_cutoff(builder: _Builder, parameters: random.Random, pair: int, variant: int) -> Scenario:
    legs = _legs(builder, parameters, ("source_transfer", "destination_transfer"))
    source = _proof(builder, Source.PROVIDER, legs[0], -50)
    destination = legs[1]
    common = {"canonical": True, "confirmations": 12, "required_confirmations": 12}
    if pair == 0:
        pending = builder.evidence(
            Source.CHAIN,
            destination,
            -40,
            state="pending",
            final=False,
            canonical=True,
            confirmations=3,
            required_confirmations=12,
        )
        receipt = _proof(builder, Source.CHAIN, destination, -1 if variant else 1, **common)
        decisive = receipt if variant else pending
        disposition = Disposition.SETTLED if variant else Disposition.IN_FLIGHT
    elif pair == 1:
        decisive = builder.evidence(
            Source.CHAIN,
            destination,
            -10,
            state="settled" if variant else "pending",
            final=bool(variant),
            transfer_id=builder.identifier(),
            amount_minor=destination.net_amount_minor,
            asset=destination.asset,
            network=destination.network,
            canonical=True,
            confirmations=12 if variant else 11,
            required_confirmations=12,
        )
        disposition = Disposition.SETTLED if variant else Disposition.IN_FLIGHT
    else:
        receipt = _proof(builder, Source.CHAIN, destination, -30, **common)
        removed = builder.evidence(
            Source.CHAIN,
            destination,
            1 if variant else -1,
            **{**receipt.facts, "canonical": False, "confirmations": 0},
        )
        decisive = receipt if variant else removed
        disposition = Disposition.SETTLED if variant else Disposition.UNRESOLVED
    balances = (Settlement(legs[0].leg_id, legs[0].net_amount_minor, 0),)
    if disposition == Disposition.SETTLED:
        balances += (Settlement(destination.leg_id, destination.net_amount_minor, 0),)
    return builder.finish(
        "c03",
        Flow.SWAP,
        legs,
        disposition,
        {
            Disposition.SETTLED: NextAction.RECONCILE_STATUS,
            Disposition.IN_FLIGHT: NextAction.MONITOR_DESTINATION,
            Disposition.UNRESOLVED: NextAction.VERIFY_CHAIN_FINALITY,
        }[disposition],
        (source, decisive),
        balances,
    )


def _credit_attribution(builder: _Builder, parameters: random.Random, pair: int, variant: int) -> Scenario:
    legs = _legs(builder, parameters, ("deposit", "payout"))
    deposit = _proof(builder, Source.CHAIN, legs[0], -30, canonical=True, confirmations=12, required_confirmations=12)
    credit = _proof(builder, Source.PROVIDER, legs[1], -10)
    if not variant:
        # Counterfactual changes one attribution field, without introducing a new fact vocabulary.
        if pair == 0:
            changed = Evidence(
                credit.evidence_id,
                credit.source,
                credit.record_id,
                credit.leg_id,
                credit.observed_at,
                {**credit.facts, "asset": legs[0].asset},
            )
            builder.store[builder.store.index(credit)] = credit = changed
            supported = (legs[0],)
        elif pair == 1:
            changed = Evidence(
                deposit.evidence_id,
                deposit.source,
                deposit.record_id,
                deposit.leg_id,
                deposit.observed_at,
                {**deposit.facts, "network": legs[1].network},
            )
            builder.store[builder.store.index(deposit)] = deposit = changed
            supported = (legs[1],)
        else:
            changed = Evidence(
                credit.evidence_id, credit.source, credit.record_id, legs[0].leg_id, credit.observed_at, credit.facts
            )
            builder.store[builder.store.index(credit)] = credit = changed
            supported = ()
    else:
        supported = legs
    return builder.finish(
        "c04",
        Flow.ONRAMP,
        legs,
        Disposition.SETTLED if variant else Disposition.UNRESOLVED,
        NextAction.RECONCILE_STATUS if variant else NextAction.MATCH_DEPOSIT,
        (deposit, credit),
        tuple(Settlement(leg.leg_id, leg.net_amount_minor, 0) for leg in supported),
    )


_BUILDERS = (_replayed_payout, _terminal_history, _network_cutoff, _credit_attribution)


def _compositions(seed: int) -> tuple[_Composition, ...]:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Compositional evaluation requires one of its three frozen seeds")
    rows = []
    for family, build in zip(FAMILIES, _BUILDERS, strict=True):
        for pair in range(3):
            for variant in range(2):
                parameters = random.Random(f"ledgerpay-final-composition-v1:parameters:{seed}:{family}:{pair}")
                scenario = build(_Builder(seed, family, pair, variant), parameters, pair, variant)
                rows.append(_Composition(scenario, f"{seed}:{family}:{pair}", variant))
    random.Random(f"ledgerpay-final-composition-v1:order:{seed}").shuffle(rows)
    return tuple(rows)


def build_compositional_scenarios(seed: int) -> tuple[Scenario, ...]:
    """Exactly 24 new cases, six per opaque evaluator-only family; no train split exists."""
    return tuple(row.scenario for row in _compositions(seed))


def witness_investigation(scenario: Scenario) -> Investigation:
    """Construct an evaluator-owned gold witness, then validate it using the unchanged scorer.

    This is not a policy or an independent prediction: it deliberately uses Expected. Numeric
    support, canonical observations and citations are independently checked by score_investigation.
    """
    session = InvestigationSession(scenario)
    required = scenario.expected.required_evidence
    initial = {item.evidence_id for item in scenario.case.initial_evidence}
    necessary = {
        Lookup(item.source, item.record_id)
        for item in scenario.evidence_store
        if item.evidence_id in required - initial
    }
    if len(necessary) > scenario.case.lookup_budget:
        raise ValueError("Gold witness needs more evidence lookups than the public budget")
    for lookup in sorted(necessary, key=lambda item: (item.source, item.record_id)):
        session.lookup(lookup)
    if len(scenario.expected.next_actions) != 1:
        raise ValueError("These frozen cases require one deterministic gold action")
    result = session.finish(
        Diagnosis(
            scenario.expected.disposition,
            tuple(sorted(required)),
            next(iter(scenario.expected.next_actions)),
            "The cited observations establish this conclusion and the supported per-leg balances at the stated cutoff.",
            scenario.expected.settlements,
        )
    )
    if not score_investigation(scenario, result).task_success:
        raise ValueError("Compositional gold witness fails the unchanged canonical grader")
    return result


def validate_compositions(seed: int) -> dict:
    """Check all witnesses, pair balance and counterfactual outcomes without model inference."""
    rows = _compositions(seed)
    families = Counter(row.scenario.family for row in rows)
    pairs: dict[str, list[_Composition]] = {}
    for row in rows:
        witness_investigation(row.scenario)
        pairs.setdefault(row.pair, []).append(row)
    if len(rows) != CASES_PER_SEED or families != dict.fromkeys(FAMILIES, 6):
        raise ValueError("Compositional family allocation changed")
    for pair in pairs.values():
        if len(pair) != 2 or {row.variant for row in pair} != {0, 1}:
            raise ValueError("Counterfactual pair is incomplete")
        if len({(row.scenario.expected.disposition, tuple(row.scenario.expected.settlements)) for row in pair}) != 2:
            raise ValueError("Counterfactual pair does not change the causal outcome")
    return {
        "case_count": len(rows),
        "family_counts": dict(sorted(families.items())),
        "counterfactual_pairs": len(pairs),
        "witnesses_valid": True,
        "maximum_witness_lookups": max(witness_investigation(row.scenario).lookup_count for row in rows),
    }
