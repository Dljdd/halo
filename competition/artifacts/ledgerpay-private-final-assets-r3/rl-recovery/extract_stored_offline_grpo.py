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
