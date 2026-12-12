"""Evaluate the solver and the LLM pipelines.

    python3 eval.py gold                      # solver on gold equations, 20 shuffled orders each
    python3 eval.py llm --model llama3.1:8b   # symbolic (LLM -> equations -> solver) vs direct CoT
"""
import argparse
import json
import random
import time
from fractions import Fraction
from pathlib import Path

from orderless import solve
from orderless import llm

DATA = Path(__file__).parent / "data" / "problems.jsonl"
OUT = Path(__file__).parent / "results"


def load():
    return [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]


def close(a, b):
    return a is not None and abs(float(a) - float(b)) <= 1e-6 * max(1, abs(float(b)))


def shuffled(program: str, rng) -> str:
    lines = program.strip().splitlines()
    eqs = [l for l in lines if not l.startswith("?")]
    ask = [l for l in lines if l.startswith("?")]
    rng.shuffle(eqs)
    return "\n".join(eqs + ask)


def run_gold(perms: int):
    rng = random.Random(2024)
    probs = load()
    ok = total = 0
    for p in probs:
        for _ in range(perms):
            total += 1
            ok += solve(shuffled(p["gold_equations"], rng)).answer == Fraction(p["answer"])
    print(f"gold equations: {ok}/{total} correct across {perms} random statement orders per problem")
    return ok == total


def run_llm(model: str, repair: bool):
    probs = load()
    rows = []
    for p in probs:
        row = {"id": p["id"], "gold": p["answer"]}
        t0 = time.time()
        eqs = llm.equations(p["question"], model)
        row["equations"] = eqs
        try:
            r = solve(eqs)
            row["symbolic"] = float(r.answer)
        except Exception as e:  # any failure of an LLM program counts as wrong
            row["symbolic"], row["error"] = None, str(e)
            if repair:
                eqs2 = llm.repair(p["question"], eqs, str(e), model)
                row["repaired_equations"] = eqs2
                try:
                    row["symbolic"] = float(solve(eqs2).answer)
                except Exception as e2:
                    row["error"] += f" | after repair: {e2}"
        row["symbolic_ok"] = close(row["symbolic"], p["answer"])
        row["symbolic_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        text, ans = llm.direct_answer(p["question"], model)
        row["direct"], row["direct_ok"] = ans, close(ans, p["answer"])
        row["direct_text"] = text
        row["direct_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"{p['id']}  symbolic {'OK ' if row['symbolic_ok'] else 'XX '} {row['symbolic']!s:>10}   "
              f"direct {'OK ' if row['direct_ok'] else 'XX '} {row['direct']!s:>10}   gold {p['answer']}", flush=True)
    n = len(rows)
    s = sum(r["symbolic_ok"] for r in rows); d = sum(r["direct_ok"] for r in rows)
    summary = {"model": model, "problems": n, "symbolic_correct": s, "direct_correct": d,
               "repair": repair,
               "symbolic_mean_s": round(sum(r["symbolic_s"] for r in rows) / n, 1),
               "direct_mean_s": round(sum(r["direct_s"] for r in rows) / n, 1)}
    print(json.dumps(summary))
    OUT.mkdir(exist_ok=True)
    (OUT / f"{model.replace(':', '_')}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gold", "llm"])
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--no-repair", action="store_true")
    a = ap.parse_args()
    if a.mode == "gold":
        raise SystemExit(0 if run_gold(a.perms) else 1)
    run_llm(a.model, not a.no_repair)
