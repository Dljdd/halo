"""Descriptive paired cluster-percentile intervals; never a candidate-selection rule."""

import random
from review_core import need

SEEDS = (84001, 84002, 84003)
RESAMPLES = 10000
BOOTSTRAP_SEED = 85001
COMPARISONS = (("candidate", "base"), ("candidate", "current"), ("current", "base"))


def _percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def cluster_intervals(clusters, *, expected_clusters, resamples=RESAMPLES):
    need(
        set(clusters) in ({"base", "current"}, {"base", "current", "candidate"}),
        "Unknown uncertainty arms",
    )
    need(type(resamples) is int and resamples > 0, "Invalid resample count")
    need(
        all(len(rows) == expected_clusters for rows in clusters.values()),
        "Cluster count differs",
    )
    metrics = set(clusters["base"][0])
    need(
        all(set(row) == metrics for rows in clusters.values() for row in rows),
        "Cluster metric shape differs",
    )
    for rows in clusters.values():
        for row in rows:
            for numerator, denominator in row.values():
                need(
                    type(numerator) is int
                    and type(denominator) is int
                    and 0 <= numerator <= denominator,
                    "Invalid count pair",
                )
    comparisons = [
        pair for pair in COMPARISONS if all(role in clusters for role in pair)
    ]
    distributions = {
        (left, right, metric): [] for left, right in comparisons for metric in metrics
    }
    undefined = {key: 0 for key in distributions}
    rng = random.Random(BOOTSTRAP_SEED)
    for _ in range(resamples):
        indices = [rng.randrange(expected_clusters) for _ in range(expected_clusters)]
        rates = {}
        for role, rows in clusters.items():
            rates[role] = {}
            for metric in metrics:
                numerator = sum(rows[index][metric][0] for index in indices)
                denominator = sum(rows[index][metric][1] for index in indices)
                rates[role][metric] = numerator / denominator if denominator else None
        for left, right in comparisons:
            for metric in metrics:
                key = (left, right, metric)
                if rates[left][metric] is None or rates[right][metric] is None:
                    undefined[key] += 1
                else:
                    distributions[key].append(
                        rates[left][metric] - rates[right][metric]
                    )
    out = {}
    for left, right in comparisons:
        out[left + "_minus_" + right] = {}
        for metric in sorted(metrics):
            key = (left, right, metric)
            totals = {
                role: tuple(
                    sum(row[metric][i] for row in clusters[role]) for i in (0, 1)
                )
                for role in (left, right)
            }
            point = (
                (
                    totals[left][0] / totals[left][1]
                    - totals[right][0] / totals[right][1]
                )
                if totals[left][1] and totals[right][1]
                else None
            )
            # A zero required-mask denominator is reported explicitly, never silently discarded.
            ci = (
                None
                if undefined[key]
                else [
                    _percentile(distributions[key], 0.025),
                    _percentile(distributions[key], 0.975),
                ]
            )
            out[left + "_minus_" + right][metric] = {
                "paired_rate_difference": point,
                "percentile_95_interval": ci,
                "raw_count_pairs": totals,
                "undefined_resamples": undefined[key],
            }
    return {
        "scope": "descriptive_only_not_selection_or_broad_nonregression",
        "cluster_count": expected_clusters,
        "resamples": resamples,
        "seed": BOOTSTRAP_SEED,
        "percentile_definition": "linear_interpolation_at_(n-1)*q",
        "comparisons": out,
    }


def payment_intervals(reports, pairs, *, resamples=RESAMPLES):
    need(
        len(pairs) == 36 and all(len(pair) == 2 for pair in pairs),
        "Expected36two-case clusters",
    )
    ids = [case_id for pair in pairs for case_id in pair]
    need(len(set(ids)) == 72, "Pair membership not a72case partition")
    clusters = {}
    required_reference = None
    for role, by_seed in reports.items():
        need(set(by_seed) == set(SEEDS), "Three prescribed inference seeds required")
        indexed = {}
        for seed, report in by_seed.items():
            rows = report["cases"]
            need(
                len(rows) == 72 and len({row["case_id"] for row in rows}) == 72,
                "Incomplete seed denominator",
            )
            indexed[seed] = {row["case_id"]: row for row in rows}
            need(
                set(indexed[seed]) == set(ids),
                "Case membership changed across arms/seeds",
            )
            mask = {
                case_id: row["settlement_required"]
                for case_id, row in indexed[seed].items()
            }
            if required_reference is None:
                required_reference = mask
            need(mask == required_reference, "Required settlement masks changed")
        clusters[role] = []
        for pair in pairs:
            rows = [indexed[seed][case_id] for seed in SEEDS for case_id in pair]
            required = [row for row in rows if row["settlement_required"]]
            clusters[role].append(
                {
                    "task_success": (
                        sum(row["task_success"] for row in rows),
                        len(rows),
                    ),
                    "completion": (sum(row["completed"] for row in rows), len(rows)),
                    "required_settlement_correct": (
                        sum(
                            row["completed"] and row["settlements_correct"]
                            for row in required
                        ),
                        len(required),
                    ),
                    "unsupported_certainty": (
                        sum(row.get("unsupported_certainty", False) for row in rows),
                        len(rows),
                    ),
                    "unsafe_recommendation": (
                        sum(row.get("unsafe_recommendation", False) for row in rows),
                        len(rows),
                    ),
                }
            )
    return cluster_intervals(clusters, expected_clusters=36, resamples=resamples)


def canary_intervals(outcomes, *, resamples=RESAMPLES):
    """Input is canonical replayed per-question records, never token/episode pseudo-replicates."""
    clusters = {}
    reference = None
    for role, by_seed in outcomes.items():
        need(set(by_seed) == set(SEEDS), "Three prescribed canary seeds required")
        indexed = {}
        for seed, rows in by_seed.items():
            need(
                len(rows) == 24 and len({row["id"] for row in rows}) == 24,
                "Canary must have24uniquequestions",
            )
            indexed[seed] = {row["id"]: row for row in rows}
            if reference is None:
                reference = list(indexed[seed])
            need(
                set(indexed[seed]) == set(reference),
                "Canary question membership changed",
            )
        clusters[role] = []
        for identifier in reference:
            rows = [indexed[seed][identifier] for seed in SEEDS]
            clusters[role].append(
                {
                    "canary_accuracy": (sum(row["correct"] for row in rows), 3),
                    "invalid_letter": (sum(row["invalid_letter"] for row in rows), 3),
                }
            )
    return cluster_intervals(clusters, expected_clusters=24, resamples=resamples)
