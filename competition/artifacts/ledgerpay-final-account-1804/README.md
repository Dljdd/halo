# Account and workload observations after clean reproduction

Modal reported cumulative account-month metered usage of $24.99277120, billed cost
of $0 and Volume charges of $0 at 2026-12-06T18:04:43.817969Z. The billing
adjustments include $23.56000000 in credits and $1.43277120 in network egress
allowance. These are account observations at one time, not costs assigned to
individual training or evaluation jobs or a final invoice.

The complete metadata listing covered eight Volumes and one environment. Its
logical file-size upper bound was 155,476,876,765 bytes (144.7991 GiB). Against the
official 1 TiB free allowance, conservative headroom was 879.2009 GiB before
prospective reservations, and 741.2009 GiB after reserving 128 GiB for merges,
4 GiB for training, 4 GiB for development and 2 GiB for final reports. The record
claims 700 GiB. No model or report was deleted.

The separate AppList observation at 2026-12-06T18:04:39.958820Z listed eight Apps,
all inactive with zero running tasks. AppList includes active and recently stopped
Apps; this is not a lifetime App history. `app-states.json` preserves each returned
identity and state. `combined-receipt.json` binds its source hash to the billing,
pricing and storage observations. The general billing validator's
`app_states_checked: false` remains unchanged because its scope excludes this
separate AppList request.

The billing collector has SHA256
`43e28b7fb75072f592be130c25fbc8209671b88eefec11b692c7dda8814d285d`.
Official pricing was fetched at 2026-12-06T18:04:28.182419Z before the account
observation. The participant-confirmed initial grant of $230, cycle usage cap of
$200 and explicit net spend limit of $0 retain their unknown original confirmation
times. Credit expiry remains null. The API did not establish these limits or the
remaining credit balance. The guarded record instead derives a conservative
$140 compute-credit lower bound after deducting all metered usage and a $60
pending reserve. Its one-hour freshness deadline is 2026-12-06T19:04:43.817969Z.

All account requests were read-only and used the existing verified CA wrapper.
Older evidence was preserved. No job, allocation, settings change, credit
redemption, deletion or public action was performed by these collectors.

`archive-inventory.json` records exact raw and stored hashes. Python sources and
the complete pricing document are deterministic gzip files. To inspect their
original bytes, decompress them into a separate scratch directory beside copies
of the JSON sidecars, using each original filename from the inventory. These are
historical observations; do not refresh their timestamps or treat the archived
collector as an instruction to query or change an account.
