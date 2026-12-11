"""Grand Evaluation Suite: 9 Real Axiomatic Systems (102 Theorems) + Zero-Goal Discovery.

Core Equational & Computational Theories (64 theorems):
  1. Group Theory             (3 bare right-axioms  -> 16 theorems up to Commutator Inverse)
  2. Boolean Algebra          (10 bare axioms       -> 22 theorems up to De Morgan & Blake Consensus)
  3. Ring Theory              (7 bare axioms        -> 15 theorems up to x*0=0 & (-x)*(-y)=x*y)
  4. SKI Combinatory Logic    (2 bare S, K axioms   -> 11 combinators up to B, M, T, C/flip)

Structural Induction & Classic TPTP Benchmarks (38 theorems):
  5. Peano Natural Number Game(4 bare Peano axioms  -> 12 theorems via Skolem-isolated induction!)
  6. TPTP GRP002-1            (Group exp 2 -> Abelian: x*x = e => x*y = y*x)
  7. TPTP RNG001-1            (Boolean Ring Commutativity: x*x = x => x+x = 0 & x*y = y*x)
  8. TPTP BOO001-1            (Horn Conditional Boolean Algebra: De Morgan via comp_unique)
  9. TPTP LAT001-1            (Lattice Theory: Idempotence from Absorption alone)

Plus PURE ZERO-GOAL AUTONOMOUS DISCOVERY (Critical-Pair Unification + Size-Exhaustive E-Graph
+ Retroactive Sleep Inter-Reduction — ZERO target theorems given!).

Run:
    python3 train_real_theories.py
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

from living_theorem import (
    Genome,
    LivingTheoremProver,
    Theory,
    build_boolean_theory,
    build_group_theory,
    build_peano_induction_theory,
    build_ring_theory,
    build_ski_theory,
    build_tptp_boo001_conditional,
    build_tptp_grp002,
    build_tptp_lat001,
    build_tptp_rng001,
    equation_key,
)


def _eval_theory(theory: Theory, *, budget: int = 700) -> Tuple[LivingTheoremProver, Dict[str, object]]:
    """Train LivingTheorem (Wake-Sleep + E-Graph + Inter-Reduction) vs Flat Bare-Axiom Search."""
    g_full = Genome(max_search_steps=budget, max_lemmas=26, max_lemma_size=16, max_term_size=26)
    g_flat = Genome(
        max_search_steps=budget,
        max_term_size=26,
        use_sleep_lemmas=False,
        use_active_forgetting=False,
        use_macro_tactics=False,
        use_cortical_guidance=False,
        use_egraph=False,
        use_inter_reduction=False,
    )

    p_full = LivingTheoremProver(theory, g_full, seed=0)
    t0 = time.perf_counter()
    atts_full, _ = p_full.train_curriculum(verify_unroll=True)
    dt_full = time.perf_counter() - t0

    p_flat = LivingTheoremProver(theory, g_flat, seed=0)
    t1 = time.perf_counter()
    atts_flat, _ = p_flat.train_curriculum(verify_unroll=True)
    dt_flat = time.perf_counter() - t1

    print("=" * 96)
    print(f"  THEORY: {theory.name}  ({len(theory.axioms)} bare axioms -> {len(theory.goals)} theorems)")
    print("=" * 96)
    for gl, af, ab in zip(theory.goals, atts_full, atts_flat):
        flat_tag = f"flat:{ab.expansions:3d}" if ab.solved else "flat:FAIL"
        orig = af.theorem.origin if af.theorem else "FAIL"
        if af.solved:
            print(
                f"    [T{gl.tier}] ✓ {gl.name:20s} | {orig:18s} | {af.compressed_steps:2d} steps "
                f"(bare={af.bare_axiom_steps:3d}) | exp={af.expansions:4d} vs {flat_tag:9s} | {gl.lhs} = {gl.rhs}"
            )
        else:
            print(
                f"    [T{gl.tier}] ✗ {gl.name:20s} | FAILED (exp={af.expansions:4d}, {flat_tag}) "
                f"| {gl.lhs} = {gl.rhs}"
            )

    s_full = sum(a.solved for a in atts_full)
    s_flat = sum(a.solved for a in atts_flat)
    e_full = sum(a.expansions for a in atts_full)
    e_flat = sum(a.expansions for a in atts_flat)
    max_bare = max((a.bare_axiom_steps for a in atts_full if a.solved), default=0)
    print(
        f"\n  SUMMARY [{theory.name}]: LivingTheorem {s_full}/{len(theory.goals)} "
        f"(exp={e_full}, {dt_full*1000:.0f} ms, {p_full.cortex.memory_bytes()/1024:.1f} KB, "
        f"max bare={max_bare})  vs  Flat {s_flat}/{len(theory.goals)} (exp={e_flat}, {dt_flat*1000:.0f} ms)"
    )

    stats = {
        "theory": theory.name,
        "axioms": len(theory.axioms),
        "total": len(theory.goals),
        "full_solved": s_full,
        "flat_solved": s_flat,
        "full_exp": e_full,
        "flat_exp": e_flat,
        "full_ms": round(dt_full * 1000, 1),
        "max_bare": max_bare,
        "ram_kb": round(p_full.cortex.memory_bytes() / 1024, 1),
    }
    return p_full, stats


def _run_zero_goal_discovery(theory: Theory, *, generations: int = 3) -> None:
    """Give LivingTheorem ONLY bare axioms (ZERO goals!) and inspect emergent textbook laws."""
    known_named: Dict[tuple, str] = {
        equation_key(gl.lhs, gl.rhs): gl.name for gl in theory.goals
    }
    prover = LivingTheoremProver(
        theory,
        Genome(max_lemmas=22, max_lemma_size=12, max_term_size=19),
        seed=0,
    )
    print("\n" + "=" * 96)
    print(f"  PURE ZERO-GOAL DISCOVERY: {theory.name} ({len(theory.axioms)} bare axioms, 0 target goals!)")
    print("=" * 96)
    reports = prover.discover_from_axioms(
        generations=generations,
        max_seed_size=5,
        max_anchor_size=5,
        anchor_expansions=32,
        seed_expansions=85,
        max_seeds_per_gen=40,
        max_discoveries_per_gen=8,
        verify_unroll=True,
    )
    matched: List[str] = []
    pruned_total = 0
    for rep in reports:
        pruned_total += len(rep.sleep_report.lemmas_pruned)
        print(
            f"\n  Generation {rep.generation} ({rep.elapsed_sec*1000:.0f} ms) "
            f"| +{len(rep.discovered)} discovered, -{len(rep.sleep_report.lemmas_pruned)} sleep inter-reduced:"
        )
        for thm in rep.discovered:
            nm = known_named.get(equation_key(thm.lhs, thm.rhs))
            tag = f"  <== ★ TEXTBOOK: {nm}" if nm else ""
            if nm:
                matched.append(nm)
            print(
                f"    • [{thm.origin:20s}] {thm.name:7s}: {thm.lhs} = {thm.rhs}  "
                f"({thm.primitive_step_count} bare steps){tag}"
            )
        if rep.sleep_report.lemmas_pruned:
            print(f"    - SLEEP INTER-REDUCED: {rep.sleep_report.lemmas_pruned}")
    print(
        f"\n  ZERO-GOAL TOTAL [{theory.name}]: {len(matched)} named textbook theorems rediscovered "
        f"({', '.join(matched)}) | {pruned_total} scaffolding lemmas retroactively dissolved in sleep!"
    )


def main() -> None:
    theories = [
        build_group_theory(),
        build_boolean_theory(),
        build_ring_theory(),
        build_ski_theory(),
        build_peano_induction_theory(),
        build_tptp_grp002(),
        build_tptp_rng001(),
        build_tptp_boo001_conditional(),
        build_tptp_lat001(),
    ]

    provers: Dict[str, LivingTheoremProver] = {}
    all_stats: List[Dict[str, object]] = []
    for th in theories:
        prover, st = _eval_theory(th, budget=700)
        provers[th.name] = prover
        all_stats.append(st)

    print("\n" + "=" * 96)
    print("  FLAGSHIP KERNEL-VERIFIED PROOFS")
    print("=" * 96)
    highlights = [
        ("BooleanAlgebra", "consensus"),
        ("RingTheory", "neg_mul_neg"),
        ("PeanoNaturalNumberGame", "add_comm"),
        ("PeanoNaturalNumberGame", "mul_assoc"),
        ("TPTP_GRP002_Exp2Abelian", "tptp_grp002_abelian"),
        ("TPTP_RNG001_BooleanRingComm", "tptp_rng001_comm"),
        ("TPTP_BOO001_HornBoolean", "demorgan_or_horn"),
    ]
    for tname, thm_name in highlights:
        p = provers[tname]
        if thm_name in p.proven_theorems:
            print("\n" + p.kernel.format_proof(p.proven_theorems[thm_name]))

    for th in [build_group_theory(), build_boolean_theory(), build_ring_theory()]:
        _run_zero_goal_discovery(th, generations=3)

    tot_full = sum(int(s["full_solved"]) for s in all_stats)
    tot_flat = sum(int(s["flat_solved"]) for s in all_stats)
    tot_goals = sum(int(s["total"]) for s in all_stats)
    tot_ef = sum(int(s["full_exp"]) for s in all_stats)
    tot_eb = sum(int(s["flat_exp"]) for s in all_stats)

    print("\n" + "=" * 96)
    print("  GRAND SUMMARY ACROSS ALL 9 REAL AXIOMATIC & TPTP SYSTEMS (102 THEOREMS)")
    print("=" * 96)
    print(f"  {'Theory':29s} | {'Ax':2s} | {'LivingTheorem':13s} | {'Flat Search':11s} | {'Expansions':16s} | {'MaxBare':7s} | {'Time':7s}")
    print("  " + "-" * 92)
    for s in all_stats:
        lt_str = f"{s['full_solved']}/{s['total']}"
        fl_str = f"{s['flat_solved']}/{s['total']}"
        ex_str = f"{s['full_exp']} vs {s['flat_exp']}"
        print(
            f"  {str(s['theory']):29s} | {int(s['axioms']):2d} | {lt_str:13s} | "
            f"{fl_str:11s} | {ex_str:16s} | {int(s['max_bare']):7d} | {float(s['full_ms']):5.0f}ms"
        )
    print("  " + "-" * 92)
    print(
        f"  {'TOTAL':29s} |    | {f'{tot_full}/{tot_goals}':13s} | "
        f"{f'{tot_flat}/{tot_goals}':11s} | {f'{tot_ef} vs {tot_eb}':16s} |"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
