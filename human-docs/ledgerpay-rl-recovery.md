# Recover stored LedgerPay RL reward groups

The [training guide](ledgerpay-training.md) describes the experiment and its limits.
From the public competition checkout, you can recover the exact executed reward
rows from the committed collection report. This uses stored prompts, raw
completions and rewards; it makes no model or White Circle requests:

```bash
python -B - <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path("competition/artifacts/ledgerpay-preparation-v2/rollouts/training-report.json")
report_raw = report_path.read_bytes()
assert hashlib.sha256(report_raw).hexdigest() == "3ac2db9cd30b9b433e4c95e6184ca07d2b15d2c41334f88039403023b7717a98"
report = json.loads(report_raw)
traces = {trace["request_index"]: trace for trace in report["request_traces"]}
rows = []
for group in report["group_results"]:
    if group["status"] != "retained":
        continue
    requests = [traces[index] for index in group["request_indices"]]
    prompt = requests[0]["messages"]
    assert all(item["case_id"] == group["case_id"] and item["messages"] == prompt for item in requests)
    assert len(requests) == len(group["candidates"])
    rows.append({
        "prompt": prompt,
        "completions": [[{"role": "assistant", "content": candidate["raw"]}] for candidate in group["candidates"]],
        "rewards": [candidate["reward"] for candidate in group["candidates"]],
    })
contents = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
digest = hashlib.sha256(contents).hexdigest()
assert len(rows) == 36 and sum(len(row["completions"]) for row in rows) == 108
assert digest == report["rows_sha256"] == "f84b985278569122c6dadc5f4437492c681b9df67a63b028c81cf9b92f624ae0"
output = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ledgerpay-halo/data/offline-grpo.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(contents)
print(json.dumps({"groups": 36, "completions": 108, "bytes": len(contents), "sha256": digest, "output": str(output)}))
PY
```

The result has 36 groups and 108 completions, with SHA256
`f84b985278569122c6dadc5f4437492c681b9df67a63b028c81cf9b92f624ae0`.
Its default destination is the existing offline-GRPO recipe's input path. For the
bounded runner, place those exact bytes in the bundle as `offline-grpo.jsonl`;
the recipe, rewards, scorer and source stay unchanged. This recovers stored data
and does not rerun training or establish an RL quality improvement.

The public Git checkout must also retain `competition/ledgerpay/rollouts.py`,
`competition/ledgerpay/whitecircle_scoring.py`, both White Circle policy and
calibration JSON files, the stored calibration report and the actual RL recipe
and measured outputs. The mixed SFT dataset does not include those methods or
reward groups. Publishing `dylowisp/ledgerpay-halo-incidents` is optional for this
local recovery route. Historical commands that fetch that repository directly
still require it to be public; use the local recovery input binding above when
keeping only the selected SFT data repository public.
