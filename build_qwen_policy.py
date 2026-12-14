import json
import statistics
from pathlib import Path
root = Path(__file__).parent
p = root / "results" / "policy.json"
data = json.loads(p.read_text())
runs = [json.loads((root / "results" / f"qwen1536_gpu{i}.json").read_text()) for i in range(4)]
for rows in (1,8,32,128,512,1024):
    vals = [next(r for r in d["rows"] if r["rows"] == rows)["latency_ms"] for d in runs]
    scores = {w: statistics.median(v["inductor"]/v[f"triton_w{w}"] for v in vals[:3]) for w in (4,8,16)}
    best = max(scores, key=scores.get)
    hold = vals[3]["inductor"]/vals[3][f"triton_w{best}"]
    accept = scores[best] >= 1.08 and hold >= 1.05
    if accept:
        data["policy"][f"{rows}x1536"] = best
    data["all_shapes"].append({"shape": [rows,1536],"warps":best,
        "train_speedup":round(scores[best],4),"heldout_speedup":round(hold,4),"accepted":accept,
        "source":"qwen1536_gpu*.json"})
p.write_text(json.dumps(data,indent=2))
print({k:v for k,v in data["policy"].items() if k.endswith("x1536")})
