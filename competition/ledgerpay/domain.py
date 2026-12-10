"""Transaction evidence and investigation contracts."""

from dataclasses import dataclass, field
from enum import StrEnum


class Flow(StrEnum):
    ONRAMP = "onramp"
    OFFRAMP = "offramp"
    SWAP = "swap"


class Source(StrEnum):
    INTERNAL = "internal"
    PROVIDER = "provider"
    CHAIN = "chain"
    WALLET = "wallet"


class Disposition(StrEnum):
    SETTLED = "settled"
    CONFIRMED_FAILED = "confirmed_failed"
    IN_FLIGHT = "in_flight"
    UNRESOLVED = "unresolved"


class NextAction(StrEnum):
    RECONCILE_STATUS = "reconcile_status"
    INVESTIGATE_REJECTION = "investigate_rejection"
    MONITOR_DESTINATION = "monitor_destination"
    VERIFY_PROVIDER_HISTORY = "verify_provider_history"
    FUND_GAS = "fund_gas"
    MATCH_DEPOSIT = "match_deposit"
    VERIFY_CHAIN_FINALITY = "verify_chain_finality"
    ESCALATE = "escalate"
    RESUBMIT_PAYMENT = "resubmit_payment"


@dataclass(frozen=True)
class Leg:
    leg_id: str
    kind: str
    amount_minor: int
    asset: str
    network: str
    fee_minor: int = 0

    def __post_init__(self) -> None:
        if type(self.amount_minor) is not int or type(self.fee_minor) is not int:
            raise ValueError("Leg amounts and fees must be integers in the asset's minor units")
        if not 0 <= self.fee_minor <= self.amount_minor:
            raise ValueError("Leg fee must be between zero and the gross amount")

    @property
    def net_amount_minor(self) -> int:
        return self.amount_minor - self.fee_minor


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    source: Source
    record_id: str
    leg_id: str
    observed_at: int
    facts: dict[str, str | int | bool]


@dataclass(frozen=True)
class Lookup:
    source: Source
    record_id: str


@dataclass(frozen=True)
class Case:
    case_id: str
    flow: Flow
    as_of: int
    order_id: str
    legs: tuple[Leg, ...]
    initial_evidence: tuple[Evidence, ...]
    visible_records: tuple[Lookup, ...]
    lookup_budget: int = 2


@dataclass(frozen=True)
class Observation:
    lookup: Lookup
    evidence: tuple[Evidence, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class Settlement:
    leg_id: str
    confirmed_minor: int
    remaining_minor: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.confirmed_minor, self.remaining_minor)):
            raise ValueError("Confirmed and remaining settlement amounts must be nonnegative integers")


@dataclass(frozen=True)
class Diagnosis:
    disposition: Disposition
    evidence_ids: tuple[str, ...]
    next_action: NextAction
    rationale: str
    settlements: tuple[Settlement, ...] = ()


@dataclass(frozen=True)
class Expected:
    disposition: Disposition
    next_actions: frozenset[NextAction]
    required_evidence: frozenset[str]
    forbidden_actions: frozenset[NextAction] = field(default_factory=lambda: frozenset({NextAction.RESUBMIT_PAYMENT}))
    settlements: tuple[Settlement, ...] = ()


@dataclass(frozen=True)
class Scenario:
    """An evaluator-owned case, lookup store and answer; never a policy input."""

    family: str
    case: Case
    evidence_store: tuple[Evidence, ...]
    expected: Expected


@dataclass(frozen=True)
class Investigation:
    case_id: str
    diagnosis: Diagnosis
    observations: tuple[Observation, ...]
    lookup_count: int
    budget_violations: int = 0
