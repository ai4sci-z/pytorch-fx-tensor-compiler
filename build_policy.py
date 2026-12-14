import json
import statistics
from pathlib import Path

root = Path(__file__).parent
runs = [json.loads((root / "results" / f"replicate_gpu{i}.json").read_text()) for i in range(4)]
policy = {}
report = []
for train_row in runs[0]["records"]:
    shape = (train_row["rows"], train_row["width"])
    values = [next(r for r in run["records"] if (r["rows"], r["width"]) == shape)["median_ms"] for run in runs]
    scores = {w: statistics.median(v["inductor"] / v[f"triton_w{w}"] for v in values[:3]) for w in (4, 8, 16)}
    warps = max(scores, key=scores.get)
    heldout = values[3]["inductor"] / values[3][f"triton_w{warps}"]
    accept = scores[warps] >= 1.08 and heldout >= 1.05
    if accept:
        policy[f"{shape[0]}x{shape[1]}"] = warps
    report.append({"shape": list(shape), "warps": warps, "train_speedup": round(scores[warps], 4),
                   "heldout_speedup": round(heldout, 4), "accepted": accept})
(root / "results" / "policy.json").write_text(json.dumps({"training_gpus": [0,1,2],
    "heldout_gpu": 3, "min_train_speedup": 1.08, "min_heldout_speedup": 1.05,
    "policy": policy, "all_shapes": report}, indent=2))
print(json.dumps({"accepted": len(policy), "total": len(report), "policy": policy}, indent=2))
