# Portable prospective evaluation

`reproduce.py` is a standalone, standard-library transport for the explicit
`ledgerpe-prospective-v2` profile. The original
`competition/ledgerpay/reproduce.py`, its archive and its pins remain unchanged.

The evaluation custodian prepares a directory containing exactly the 17 legacy
source modules listed in `SOURCE_MODULES`, the four new modules listed in
`PROSPECTIVE_MODULES`, and the seven files listed in `INPUT_FILES`. The latter are
the evaluation manifest, TEST cases and fixtures, TEST pairs, execution protocol,
and two canary files. DEV cases and gold are excluded. The main manifest can
describe both splits; verification opens only the TEST split and its canary.

Packing copies and hashes opaque bytes without importing source or interpreting
fixtures. Do not stage real held-out inputs until the custodian releases them
after selected weights are sealed. Use fresh output paths outside any checkout:

```sh
python competition/ledgerpe_evaluation/reproduce.py pack \
  --input-bundle /tmp/ledgerpe-v2-custodian-bundle \
  --archive /tmp/ledgerpe-v2-evaluation-harness.zip
```

Retain the resulting archive SHA256. The ZIP has deterministic timestamps and a
canonical inventory binding every source and fixture byte. Missing, extra,
duplicate, nonregular, symlink and traversal entries are rejected. Files are
bounded to 10 MiB, and the whole payload and expansion to 16 MiB.

After release, a copied standalone script works beside either clean Halo checkout
without installing submission packages. This example checks its contract and
makes no model requests:

```sh
python /tmp/ledgerpe-v2-reproduce.py run \
  --profile ledgerpe-prospective-v2 \
  --archive /tmp/ledgerpe-v2-evaluation-harness.zip \
  --sha256 ARCHIVE_SHA256 \
  --work-dir /tmp/ledgerpe-v2-contract-check \
  --check-only
```

For an approved public release, replace `--archive` with `--dataset OWNER/REPO
--revision IMMUTABLE_40_CHARACTER_COMMIT --filename
ledgerpe-v2-evaluation-harness.zip`, keeping the exact archive SHA256. Downloads
use HTTPS Hugging Face hosts only, at most four redirects, bounded bytes and
timeouts, and no authorization header. System proxy routing is retained. Verify
the standalone script's published SHA256 before executing it, too.

To score one already served model, replace `--check-only` with:

```text
--base-url http://127.0.0.1:19001/v1 --model EXPLICIT_SERVED_ALIAS
--output /tmp/ledgerpe-v2-one-model-results --global-deadline-seconds 3300
```

Use one command per served base or candidate, with fresh scratch/results for each.
The scorer uses the same 72 unique TEST cases under three inference seeds, plus
24 unique canary questions under three seeds: 216 and 72 evaluations respectively.
Retain all reports and failures. The bootstrap starts no model server, installs
nothing, uploads nothing, and performs no automatic job retries.

The isolated `-I` child binds `competition` to extracted source, drops inherited
credentials and `PYTHONPATH`, and writes outside the checkout. SHA verification
identifies reviewed code; it does not sandbox arbitrary code. The bootstrap's
receipt explicitly leaves serving identity and complete paired comparison
unverified. A contract check or zero exit establishes neither model quality nor
public availability. Real end-to-end verification is a separate recorded action.

The transport tests use synthetic source/fixtures only:

```sh
python -m unittest competition.ledgerpe_evaluation.tests.test_reproduce -v
```
