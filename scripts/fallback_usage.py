import os, sys, runpy
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from src.pipeline import crag_pipeline as cp

orig = cp._answer
def wrapped(query, *a, **k):
    print("    >> _answer called (LLM fallback or year guard) for the next result", flush=True)
    return orig(query, *a, **k)
cp._answer = wrapped
target = sys.argv[1]
sys.argv = [target]
runpy.run_path(target, run_name="__main__")
