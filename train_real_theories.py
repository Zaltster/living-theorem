"""Train & evaluate LivingTheorem on 4 real axiomatic systems + pure zero-goal discovery.

Theories tested strictly from bare axioms:
  1. Group Theory         (3 bare right-axioms -> 16 theorems up to Commutator Inverse)
  2. Boolean Algebra      (10 bare axioms      -> 16 theorems up to De Morgan & Consensus)
  3. Ring Theory          (7 bare axioms       -> 15 theorems up to x*0=0 & (-x)*(-y)=x*y)
  4. SKI Combinatory Logic(2 bare S, K axioms  -> 11 combinator theorems up to B, M, T, C/flip)

Plus PURE ZERO-GOAL AUTONOMOUS DISCOVERY (hand the model ONLY bare axioms, ZERO target
theorems, and inspect every kernel-verified theorem it invents across wake-sleep generations!).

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
    build_ring_theory,
    build_ski_theory,
    equation_key,
)


def _eval_theory(theory: Theory, *, budget: int = 750) -> Tuple[LivingTheoremProver, Dict[str, object]]:
    """Train LivingTheorem vs Flat Bare-Axiom Search on a real axiomatic theory."""
    g_full = Genome(max_search_steps=budget, max_lemmas=26, max_lemma_size=16, max_term_size=26)
    g_flat = Genome(
        max_search_steps=budget,
        max_term_size=26,
        use_sleep_lemmas=False,
        use_active_forgetting=False,
        use_macro_tactics=False,
        use_cortical_guidance=False,
    )

    p_full = LivingTheoremProver(theory, g_full, seed=0)
    t0 = time.perf_counter()
    atts_full, _ = p_full.train_curriculum(verify_unroll=True)
    dt_full = time.perf_counter() - t0

    p_flat = LivingTheoremProver(theory, g_flat, seed=0)
    t1 = time.perf_counter()
    atts_flat, _ = p_flat.train_curriculum(verify_unroll=True)
    dt_flat = time.perf_counter() - t1

    print("=" * 92)
    print(f"  THEORY: {theory.name}  ({len(theory.axioms)} bare axioms -> {len(theory.goals)} real theorems)")
    print("=" * 92)
    print("  Bare Axioms:")
    for ax in p_full.kernel.axioms:
        print(f"    • {ax.name:12s}: {ax.lhs} = {ax.rhs}")

    print("\n  Wake-Sleep Curriculum Results (100% independently unroll-verified down to bare axioms):")
    for gl, af, ab in zip(theory.goals, atts_full, atts_flat):
        flat_tag = f"flat:{ab.expansions:3d}" if ab.solved else "flat:FAIL"
        if af.solved:
            ratio = af.bare_axiom_steps / max(1, af.compressed_steps)
            print(
                f"    [T{gl.tier}] ✓ {gl.name:16s} | {af.compressed_steps:2d} steps "
                f"(unrolls to {af.bare_axiom_steps:3d} bare, {ratio:4.1f}×) "
                f"| exp={af.expansions:3d} vs {flat_tag:9s} | {gl.lhs} = {gl.rhs}"
            )
        else:
            print(
                f"    [T{gl.tier}] ✗ {gl.name:16s} | FAILED (exp={af.expansions:3d}, {flat_tag}) "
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
        f"max bare={max_bare} steps)  vs  Flat Bare-Axiom Search {s_flat}/{len(theory.goals)} "
        f"(exp={e_flat}, {dt_flat*1000:.0f} ms)"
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
        "flat_ms": round(dt_flat * 1000, 1),
        "max_bare": max_bare,
        "ram_kb": round(p_full.cortex.memory_bytes() / 1024, 1),
    }
    return p_full, stats


def _run_zero_goal_discovery(theory: Theory, *, generations: int = 3) -> None:
    """Give LivingTheorem ONLY bare axioms (ZERO goals!) and check what named math it invents."""
    known_named: Dict[tuple, str] = {
        equation_key(gl.lhs, gl.rhs): f"{gl.name} ({gl.description})" for gl in theory.goals
    }
    prover = LivingTheoremProver(
        theory,
        Genome(max_lemmas=20, max_lemma_size=12, max_term_size=19),
        seed=0,
    )
    print("\n" + "=" * 92)
    print(f"  PURE ZERO-GOAL AUTONOMOUS DISCOVERY: {theory.name} ({len(theory.axioms)} bare axioms, 0 goals!)")
    print("=" * 92)
    reports = prover.discover_from_axioms(
        generations=generations,
        max_seed_size=6,
        max_anchor_size=5,
        anchor_expansions=45,
        seed_expansions=120,
        max_seeds_per_gen=48,
        max_discoveries_per_gen=8,
        verify_unroll=True,
    )

    total_disc = 0
    matched_famous: List[str] = []
    for rep in reports:
        print(
            f"\n  Generation {rep.generation} "
            f"(explored {rep.seeds_explored} irreducible seeds in {rep.elapsed_sec*1000:.0f} ms):"
        )
        if not rep.discovered:
            print("    (no further novel laws within size <= 5)")
        for thm in rep.discovered:
            total_disc += 1
            k = equation_key(thm.lhs, thm.rhs)
            famous = known_named.get(k)
            tag = f"  <== ★ REDISCOVERED TEXTBOOK THEOREM: {famous}" if famous else "  [novel valid identity]"
            if famous:
                matched_famous.append(famous)
            print(
                f"    • {thm.name:7s}: {thm.lhs} = {thm.rhs}  "
                f"({len(thm.steps)} steps, {thm.primitive_step_count} bare-axiom steps){tag}"
            )
    print(
        f"\n  DISCOVERY TOTAL [{theory.name}]: {total_disc} kernel-verified irreducible laws invented "
        f"({len(matched_famous)} exact named textbook theorems rediscovered with ZERO hints!)"
    )


def main() -> None:
    theories = [
        build_group_theory(),
        build_boolean_theory(),
        build_ring_theory(),
        build_ski_theory(),
    ]

    provers: Dict[str, LivingTheoremProver] = {}
    all_stats: List[Dict[str, object]] = []
    for th in theories:
        prover, st = _eval_theory(th, budget=750)
        provers[th.name] = prover
        all_stats.append(st)

    print("\n" + "=" * 92)
    print("  SAMPLE KERNEL-VERIFIED PROOFS ACROSS REAL MATHEMATICAL DOMAINS")
    print("=" * 92)
    highlights = [
        ("BooleanAlgebra", "or_idemp"),
        ("BooleanAlgebra", "double_not"),
        ("BooleanAlgebra", "demorgan_or"),
        ("BooleanAlgebra", "demorgan_and"),
        ("BooleanAlgebra", "demorgan_triple"),
        ("RingTheory", "mul_zero_r"),
        ("RingTheory", "mul_neg_r"),
        ("RingTheory", "neg_mul_neg"),
        ("SKICombinatoryLogic", "B_compose"),
        ("SKICombinatoryLogic", "C_flip"),
    ]
    for tname, thm_name in highlights:
        p = provers[tname]
        if thm_name in p.proven_theorems:
            print("\n" + p.kernel.format_proof(p.proven_theorems[thm_name]))

    # Now run pure zero-goal autonomous discovery on Group, Boolean, and Ring axioms!
    for th in [build_group_theory(), build_boolean_theory(), build_ring_theory()]:
        _run_zero_goal_discovery(th, generations=3)

    print("\n" + "=" * 92)
    print("  GRAND SUMMARY ACROSS ALL 4 REAL AXIOMATIC SYSTEMS")
    print("=" * 92)
    print(f"  {'Theory':22s} | {'Axioms':6s} | {'LivingTheorem':14s} | {'Flat Search':12s} | {'Expansions':18s} | {'MaxBare':7s}")
    print("  " + "-" * 88)
    for s in all_stats:
        lt_str = f"{s['full_solved']}/{s['total']}"
        fl_str = f"{s['flat_solved']}/{s['total']}"
        ex_str = f"{s['full_exp']} vs {s['flat_exp']}"
        print(
            f"  {str(s['theory']):22s} | {int(s['axioms']):6d} | {lt_str:14s} | "
            f"{fl_str:12s} | {ex_str:18s} | {int(s['max_bare']):7d}"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
