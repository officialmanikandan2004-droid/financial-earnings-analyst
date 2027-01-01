"""Check that eval/final_set_v1.json still matches its recorded checksum.

The hash is taken over a canonical re-serialisation of the JSON, so line-ending
changes (Git on Windows) do not matter; any change to content does.

    python eval/verify_frozen.py
"""
import hashlib
import json
import sys
from pathlib import Path

d = Path(__file__).resolve().parent
doc = json.loads((d / "final_set_v1.json").read_text(encoding="utf-8"))
canon = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
got = hashlib.sha256(canon.encode("utf-8")).hexdigest()
want = (d / "final_set_v1.sha256").read_text().strip()
n = len(doc["questions"])
if got == want:
    print(f"OK  final_set_v1.json unchanged ({n} questions, sha256 {got[:16]}...)")
else:
    print("MISMATCH - the frozen test set was modified!")
    sys.exit(1)
