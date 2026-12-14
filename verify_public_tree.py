"""Check archived public benchmarks for local identifiers and unsafe files."""

from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent
TEXT_SUFFIXES = {".md", ".py", ".json", ".csv", ".txt", ".sha256", ".yaml", ".yml"}
IDENTIFIERS = re.compile(
    r"/(?:Users|home)/[^/]+(?:/|$)|/root(?:/|$)|GPU-[0-9a-f]{8}-[0-9a-f-]{27,}|"
    r"(?:[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})|"
    r"https?://[^\s/@:]+:[^\s/@]+@|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    r"hf_[A-Za-z0-9]{24,}|AKIA[A-Z0-9]{16})\b",
    re.IGNORECASE,
)


def tracked_files():
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    )
    return [ROOT / name.decode() for name in result.stdout.split(b"\0") if name]


def main():
    for path in tracked_files():
        relative = path.relative_to(ROOT)
        if any(part in {".venv", "__pycache__", ".cache"} for part in relative.parts):
            raise SystemExit(f"runtime artifact is tracked: {relative}")
        if path.suffix.lower() in {".pyc", ".so", ".cubin", ".safetensors", ".gguf"}:
            raise SystemExit(f"generated binary or model data is tracked: {relative}")
        if path.suffix.lower() in TEXT_SUFFIXES and path.name != "verify_public_tree.py":
            content = path.read_bytes().decode("utf-8")
            if IDENTIFIERS.search(content):
                raise SystemExit(f"local identifier or credential pattern in: {relative}")

    print("Public source tree checks passed.")


if __name__ == "__main__":
    main()
