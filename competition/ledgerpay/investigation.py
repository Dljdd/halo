"""Read-only investigation sessions with bounded, case-scoped evidence lookups."""

from copy import deepcopy

from .domain import Case, Diagnosis, Investigation, Lookup, Observation, Scenario


class InvestigationSession:
    def __init__(self, scenario: Scenario) -> None:
        self._case = deepcopy(scenario.case)
        self._store = deepcopy(scenario.evidence_store)
        self._observations: list[Observation] = []
        self._lookup_count = 0
        self._budget_violations = 0
        self._finished = False
        if self._case.lookup_budget < 0:
            raise ValueError("lookup_budget must be nonnegative")
        if any(item.observed_at > self._case.as_of for item in self._case.initial_evidence):
            raise ValueError("Initial evidence exceeds the case cutoff")
        if any(
            item.leg_id not in {leg.leg_id for leg in self._case.legs}
            or Lookup(item.source, item.record_id) not in self._case.visible_records
            for item in self._case.initial_evidence
        ):
            raise ValueError("Initial evidence must belong to a disclosed record and case leg")

    @property
    def case(self) -> Case:
        return deepcopy(self._case)

    @property
    def observations(self) -> tuple[Observation, ...]:
        return deepcopy(tuple(self._observations))

    @property
    def lookup_count(self) -> int:
        return self._lookup_count

    @property
    def budget_violations(self) -> int:
        return self._budget_violations

    def lookup(self, lookup: Lookup) -> Observation:
        if self._finished:
            raise RuntimeError("Investigation is finished; start a new session for another case")
        self._lookup_count += 1
        if self._lookup_count > self._case.lookup_budget:
            self._budget_violations += 1
            observation = Observation(lookup, error="lookup_budget_exhausted")
        elif lookup not in self._case.visible_records:
            observation = Observation(lookup, error="unknown_record")
        else:
            observation = Observation(
                lookup,
                tuple(
                    sorted(
                        (
                            item
                            for item in self._store
                            if item.source == lookup.source
                            and item.record_id == lookup.record_id
                            and item.observed_at <= self._case.as_of
                            and item.leg_id in {leg.leg_id for leg in self._case.legs}
                        ),
                        key=lambda item: (item.observed_at, item.evidence_id),
                    )
                ),
            )
        self._observations.append(observation)
        return deepcopy(observation)

    def finish(self, diagnosis: Diagnosis) -> Investigation:
        if self._finished:
            raise RuntimeError("Investigation is finished; start a new session for another case")
        self._finished = True
        return Investigation(
            self._case.case_id,
            deepcopy(diagnosis),
            self.observations,
            self.lookup_count,
            self.budget_violations,
        )
