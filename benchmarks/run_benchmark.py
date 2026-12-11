"""Multi-seed head-to-head benchmark on the 16-theorem Group Theory ladder from 3 bare axioms.

Compares 6 provers under the EXACT SAME expansion budget (450 expansions/theorem):
  1. LivingTheorem (Full)              : Self-growing sleep lemmas + SEQ macros + active forgetting + cortical TD(lambda)
  2. LivingTheorem (- Active Forget)   : Unbounded lemma growth (no pruning cap)
  3. LivingTheorem (- Cortical TD)     : Sleep lemmas only, zero cortical prototype guidance
  4. LivingTheorem (- Sleep Lemmas)    : Cortical TD(lambda) guidance only on the 3 bare axioms
  5. Gradient MLP-REINFORCE (AdamW)    : 2-layer 64-unit ReLU MLP trained via AdamW REINFORCE on +1/-1 trajectories
  6. Flat Bare-Axiom Search            : Exact same bidirectional search using ONLY the 3 bare axioms
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from benchmarks.baselines import NeuralReinforceGuidingMLP
from living_theorem import (
    Genome,
    LivingTheoremCortex,
    LivingTheoremProver,
    build_group_theory,
    encode_proof_state,
)

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def _run_one(kind: str, seed: int) -> Dict[str, Any]:
    th = build_group_theory()
    t0 = time.perf_counter()

    if kind == "LivingTheorem (Full)":
        prover = LivingTheoremProver(th, Genome(), seed=seed)
        atts, _ = prover.train_curriculum(verify_unroll=True)
        mem = prover.cortex.memory_bytes()
        n_lemmas = sum(not n.is_pinned for n in prover.cortex.rules.values())
        n_macros = len(prover.cortex.macros)
    elif kind == "LivingTheorem (- Active Forget)":
        g = Genome(use_active_forgetting=False, max_lemmas=100)
        prover = LivingTheoremProver(th, g, seed=seed)
        atts, _ = prover.train_curriculum(verify_unroll=True)
        mem = prover.cortex.memory_bytes()
        n_lemmas = sum(not n.is_pinned for n in prover.cortex.rules.values())
        n_macros = len(prover.cortex.macros)
    elif kind == "LivingTheorem (- Cortical TD)":
        g = Genome(use_cortical_guidance=False, use_macro_tactics=False)
        prover = LivingTheoremProver(th, g, seed=seed)
        atts, _ = prover.train_curriculum(verify_unroll=True)
        mem = prover.cortex.memory_bytes()
        n_lemmas = sum(not n.is_pinned for n in prover.cortex.rules.values())
        n_macros = len(prover.cortex.macros)
    elif kind == "LivingTheorem (- Sleep Lemmas)":
        g = Genome(use_sleep_lemmas=False, use_macro_tactics=False, use_egraph=False, use_superposition=False)
        prover = LivingTheoremProver(th, g, seed=seed)
        atts, _ = prover.train_curriculum(verify_unroll=True)
        mem = prover.cortex.memory_bytes()
        n_lemmas = 0
        n_macros = 0
    elif kind == "Flat Bare-Axiom Search":
        g = Genome(use_sleep_lemmas=False, use_macro_tactics=False, use_cortical_guidance=False, use_egraph=False, use_superposition=False)
        prover = LivingTheoremProver(th, g, seed=seed)
        atts, _ = prover.train_curriculum(verify_unroll=True)
        mem = prover.cortex.memory_bytes()
        n_lemmas = 0
        n_macros = 0
    elif kind == "Gradient MLP-REINFORCE (AdamW)":
        g = Genome(use_sleep_lemmas=False, use_macro_tactics=False, use_cortical_guidance=False, use_egraph=False, use_superposition=False)
        prover = LivingTheoremProver(th, g, seed=seed)
        action_keys = [(ax.name, d) for ax in prover.kernel.axioms for d in (1, -1)]
        mlp = NeuralReinforceGuidingMLP(LivingTheoremCortex.STATE_DIM, action_keys, hidden_dim=64, lr=3e-3, seed=seed)
        atts = []
        for gl in th.goals:
            att = prover.prove(gl, learn=False, verify_unroll=True, custom_scorer=mlp.score_action)
            atts.append(att)
            if att.solved and att.theorem is not None:
                traj = []
                c = gl.lhs
                for st in att.theorem.steps:
                    traj.append((encode_proof_state(c, gl.rhs), st.rule_name, st.direction))
                    c = st.result_term
                mlp.reinforce_trajectory(traj, reward=1.0)
        mem = mlp.memory_bytes()
        n_lemmas = 0
        n_macros = 0
    else:
        raise ValueError(kind)

    dt = time.perf_counter() - t0
    solved_all = sum(a.solved for a in atts)
    solved_deep = sum(a.solved for a, gl in zip(atts, th.goals) if gl.tier >= 3)
    solved_t4 = sum(a.solved for a, gl in zip(atts, th.goals) if gl.tier == 4)
    total_exp = sum(a.expansions for a in atts)
    solved_atts = [a for a in atts if a.solved and a.compressed_steps > 0]
    avg_comp = float(np.mean([a.bare_axiom_steps / float(a.compressed_steps) for a in solved_atts])) if solved_atts else 1.0
    max_bare = max((a.bare_axiom_steps for a in solved_atts), default=0)

    return {
        "kind": kind,
        "seed": seed,
        "solved": solved_all,
        "solved_deep": solved_deep,
        "solved_t4": solved_t4,
        "total_expansions": total_exp,
        "avg_compression": avg_comp,
        "max_bare_axiom_steps": max_bare,
        "elapsed_ms": dt * 1000.0,
        "bytes": mem,
        "lemmas": n_lemmas,
        "macros": n_macros,
        "per_goal": {a.goal_name: {"solved": a.solved, "steps": a.compressed_steps, "bare": a.bare_axiom_steps, "exp": a.expansions} for a in atts},
    }


def main() -> None:
    kinds = [
        "LivingTheorem (Full)",
        "LivingTheorem (- Active Forget)",
        "LivingTheorem (- Cortical TD)",
        "LivingTheorem (- Sleep Lemmas)",
        "Gradient MLP-REINFORCE (AdamW)",
        "Flat Bare-Axiom Search",
    ]
    seeds = [0, 1, 2, 3, 4]
    summary: Dict[str, Any] = {}

    print("Running 5-seed head-to-head Group Theory benchmark (16 theorems from 3 bare axioms)...\n")
    for k in kinds:
        rows = [_run_one(k, s) for s in seeds]
        summary[k] = {
            "solved_mean": float(np.mean([r["solved"] for r in rows])),
            "solved_std": float(np.std([r["solved"] for r in rows], ddof=1)),
            "deep_mean": float(np.mean([r["solved_deep"] for r in rows])),
            "t4_mean": float(np.mean([r["solved_t4"] for r in rows])),
            "exp_mean": float(np.mean([r["total_expansions"] for r in rows])),
            "comp_mean": float(np.mean([r["avg_compression"] for r in rows])),
            "max_bare": int(np.max([r["max_bare_axiom_steps"] for r in rows])),
            "ms_mean": float(np.mean([r["elapsed_ms"] for r in rows])),
            "kb": float(np.mean([r["bytes"] for r in rows])) / 1024.0,
            "lemmas_mean": float(np.mean([r["lemmas"] for r in rows])),
            "macros_mean": float(np.mean([r["macros"] for r in rows])),
            "seed0": rows[0],
        }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"{'Prover':34s} | {'Solved':8s} | {'Deep(T3-4)':10s} | {'Expansions':10s} | {'Compress':8s} | {'MaxBare':7s} | {'Time':8s} | {'RAM':7s}")
    print("-" * 112)
    for k in kinds:
        d = summary[k]
        print(
            f"{k:34s} | {d['solved_mean']:4.1f}/16  | {d['deep_mean']:4.1f}/8     | "
            f"{d['exp_mean']:10.1f} | {d['comp_mean']:6.2f}x  | {d['max_bare']:5d}   | "
            f"{d['ms_mean']:6.1f}ms | {d['kb']:5.1f}KB"
        )
    print(f"\nSaved full benchmark results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
