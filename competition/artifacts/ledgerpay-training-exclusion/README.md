# Training-only exclusion receipt

The custodian supplied [one training-ID exclusion](exclusions.json) after the
raw curriculum failed a stronger normalized-overlap check. No final-test IDs,
fixtures or answers were supplied to the exporter. The raw source, fixtures
and coverage receipt remain unchanged.

[filter.py](filter.py) verifies the three raw input hashes, pairs source and
fixture case IDs, and removes exactly the authorized case from each file.
Every retained JSONL line preserves its original bytes and order. No row was
rewritten or replaced. The [filter receipt](filter-receipt.json) records raw
and remaining file hashes, ordered row-hash digests, excluded row hashes and
remaining coverage. Its script and exclusion-receipt hashes identify the exact
reproduction inputs.

The operation wrote 479 paired rows to a new directory and verified all raw
inputs again before finishing. Filtering does not establish clearance: the
receipt retains false audit/clearance flags from this stage. Independent
teacher replay and overlap re-audit are required before Arrow export or model
training. Those later results must remain separate evidence.
