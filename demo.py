"""Interactive showcase of LivingTheorem: learning Group Theory & Peano Arithmetic from bare axioms.

Run:
    python3 demo.py
"""

from __future__ import annotations

from living_theorem import (
    Genome,
    LivingTheoremProver,
    Var,
    build_group_theory,
    build_peano_theory,
    e,
    encode_proof_state,
    inv,
    mul,
)


def main() -> None:
    theory = build_group_theory()
    prover = LivingTheoremProver(theory, Genome(), seed=0)

    print("=" * 84)
    print("  LIVINGTHEOREM — SELF-GROWING, GRADIENT-FREE FORMAL THEOREM PROVER")
    print("=" * 84)
    print("\n1. STARTING FROM ONLY 3 BARE GROUP THEORY AXIOMS (0 theorems, 0 prototypes):")
    for ax in prover.kernel.axioms:
        print(f"   • {ax.name:6s}: {ax.lhs} = {ax.rhs}")

    print("\n2. AUTONOMOUS UNSUPERVISED CURIOSITY (no target RHS given!):")
    x, y = Var("x"), Var("y")
    seeds = [mul(mul(x, e), e), mul(mul(x, y), inv(y)), mul(mul(x, e), inv(x))]
    disc = prover.autonomous_curiosity_discover(seeds, max_depth=4)
    for d in disc:
        print(f"   ★ Discovered & kernel-verified: {d.name}: {d.lhs} = {d.rhs} ({d.primitive_step_count} bare steps)")
    prover.sleep()

    print("\n3. WAKE–SLEEP PROVING ACROSS THE 16-THEOREM GROUP THEORY LADDER (Tiers 1 → 4):")
    attempts, _ = prover.train_curriculum(verify_unroll=True)
    solved_n = sum(a.solved for a in attempts)
    for att, gl in zip(attempts, theory.goals):
        if att.solved:
            ratio = att.bare_axiom_steps / max(1, att.compressed_steps)
            print(
                f"   [T{gl.tier}] ✓ {att.goal_name:16s} | {att.compressed_steps:2d} steps "
                f"(unrolls to {att.bare_axiom_steps:2d} bare-axiom steps, {ratio:4.1f}× compression) "
                f"| exp={att.expansions:3d} | {att.elapsed_sec*1000:5.1f} ms"
            )
        else:
            print(f"   [T{gl.tier}] ✗ {att.goal_name:16s} | FAILED ({att.expansions} expansions)")

    print(f"\n   TOTAL: {solved_n}/{len(attempts)} SOLVED — 100% independently verified down to bare axioms!")
    print(
        f"   BRAIN SIZE: {prover.cortex.size} cortical prototypes | "
        f"{sum(not n.is_pinned for n in prover.cortex.rules.values())} crystallized lemmas | "
        f"{len(prover.cortex.macros)} SEQ macro-tactics | {prover.cortex.memory_bytes()/1024:.1f} KB RAM"
    )

    print("\n4. SAMPLE HUMAN-READABLE KERNEL-VERIFIED PROOFS:")
    for nm in ["left_inv", "socks_and_shoes", "commutator_inv"]:
        if nm in prover.proven_theorems:
            print("\n" + prover.kernel.format_proof(prover.proven_theorems[nm]))

    print("\n5. NATIVE INTERPRETABILITY — SELF-GROWN LIBRARY & EXACT PROVENANCE:")
    print(f"   {'Rule':18s} | {'Origin':19s} | {'Epoch':5s} | {'BareSteps':9s} | {'Uses':4s} | Equation")
    print("   " + "-" * 86)
    for row in prover.cortex.library_summary():
        print(
            f"   {str(row['name']):18s} | {str(row['origin']):19s} | {int(row['epoch']):5d} | "
            f"{int(row['bare_axiom_steps']):9d} | {int(row['uses']):4d} | {row['equation']}"
        )

    # Show exact prototype attribution on a real proof state!
    sample_state = encode_proof_state(inv(mul(x, y)), mul(inv(y), inv(x)))
    attrib = prover.cortex.explain_choice(sample_state, "socks_and_shoes", 1)
    print(f"\n   Attribution for rule 'socks_and_shoes' on (x * y)⁻¹ ≟ y⁻¹ * x⁻¹:")
    print(f"     score={attrib['score']} | global_prior={attrib['global_prior']} | top_prototypes={attrib['top_prototypes']}")

    # Quick theory-agnostic check on Peano Addition
    peano = build_peano_theory()
    p_prover = LivingTheoremProver(peano, Genome(), seed=0)
    p_atts, _ = p_prover.train_curriculum(verify_unroll=True)
    print(f"\n6. THEORY-AGNOSTIC CHECK — Peano Addition: {sum(a.solved for a in p_atts)}/{len(p_atts)} solved & unroll-verified!")
    print("=" * 84)


if __name__ == "__main__":
    main()
