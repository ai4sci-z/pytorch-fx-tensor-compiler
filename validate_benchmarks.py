"""Validate curated measurements and their raw-trace references."""

from pathlib import Path
import hashlib
import json
import re


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT / "benchmarks"
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27,}", re.IGNORECASE)
PERSONAL_PATH = re.compile(r"/(?:Users|home)/[^/]+(?:/|$)|/root(?:/|$)")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_public_metadata(path):
    text = path.read_text(encoding="utf-8")
    if GPU_UUID.search(text) or PERSONAL_PATH.search(text):
        raise ValueError(f"device identifier or personal path found in {path.relative_to(ROOT)}")


def check_references(path, obj):
    if isinstance(obj, dict):
        trace = obj.get("trace")
        if trace:
            target = (path.parent / trace).resolve()
            if not target.is_relative_to(BENCHMARKS.resolve()) or not target.is_file():
                raise ValueError(f"missing trace referenced by {path.relative_to(ROOT)}: {trace}")
        ptx = obj.get("ptx")
        ptx_digest = obj.get("ptx_sha256")
        if ptx:
            target = (path.parent / ptx).resolve()
            if not target.is_relative_to(BENCHMARKS.resolve()) or not target.is_file():
                raise ValueError(f"missing PTX referenced by {path.relative_to(ROOT)}: {ptx}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if not ptx_digest or actual != ptx_digest:
                raise ValueError(f"PTX digest mismatch for {path.relative_to(ROOT)}: {ptx}")
        for value in obj.values():
            check_references(path, value)
    elif isinstance(obj, list):
        for value in obj:
            check_references(path, value)


def main():
    records = sorted(BENCHMARKS.rglob("*.json"))
    if not records:
        raise ValueError("no benchmark JSON files found")
    for path in records:
        check_public_metadata(path)
        data = read_json(path)
        check_references(path, data)

    required = {
        "mixed-output-shapes/partition.json",
        "mixed-output-shapes/retest/partition.json",
        "row-tile/5561/row_tile.json",
        "row-tile/3167/row_tile.json",
        "softmax-cse/7711/ablation.json",
        "softmax-cse/3983/ablation.json",
        "qwen-split-kv.json",
        "qwen-grouped-attention.json",
    }
    missing = required - {p.relative_to(BENCHMARKS).as_posix() for p in records}
    if missing:
        raise ValueError(f"missing benchmark records: {sorted(missing)}")
    print(f"Validated {len(records)} benchmark JSON files and their trace references.")


if __name__ == "__main__":
    main()
