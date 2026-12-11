"""End-to-end tests for LivingTheoremProver: Group Theory (16/16), Peano (6/6), curiosity, & forgetting."""

from __future__ import annotations

import unittest

from living_theorem import (
    Genome,
    LivingTheoremProver,
    Var,
    build_group_theory,
    build_peano_theory,
    e,
    inv,
    mul,
)


class TestLivingTheoremProver(unittest.TestCase):
    def test_solves_all_16_group_theory_theorems_from_3_bare_axioms(self) -> None:
        th = build_group_theory()
        prover = LivingTheoremProver(th, Genome(), seed=0)
        attempts, _ = prover.train_curriculum(verify_unroll=True)

        solved = [a for a in attempts if a.solved]
        self.assertEqual(len(solved), len(th.goals))
        for att in solved:
            self.assertTrue(att.unroll_verified, f"{att.goal_name} failed bare-axiom unroll!")
            self.assertIsNotNone(att.theorem)
            assert att.theorem is not None
            self.assertTrue(prover.kernel.verify(att.theorem))

        # Verify dramatic compression on deep Tier 4 theorems!
        comm = prover.proven_theorems["commutator_inv"]
        self.assertLessEqual(len(comm.steps), 8)
        self.assertGreaterEqual(comm.primitive_step_count, 20)

        # Verify native interpretability / provenance outputs
        lib = prover.cortex.library_summary()
        self.assertGreater(len(lib), 3)
        self.assertGreater(len(prover.cortex.macros), 0)
        self.assertGreater(len(prover.cortex.provenance_log), 5)

    def test_solves_peano_addition_theory_agnostically(self) -> None:
        th = build_peano_theory()
        prover = LivingTheoremProver(th, Genome(), seed=0)
        attempts, _ = prover.train_curriculum(verify_unroll=True)
        self.assertEqual(sum(a.solved for a in attempts), len(th.goals))
        self.assertTrue(all(a.unroll_verified for a in attempts))

    def test_autonomous_curiosity_discovery_without_targets(self) -> None:
        th = build_group_theory()
        prover = LivingTheoremProver(th, Genome(), seed=1)
        x, y = Var("x"), Var("y")
        seeds = [
            mul(mul(x, e), e),
            mul(mul(x, y), inv(y)),
            mul(mul(x, e), inv(x)),
        ]
        found = prover.autonomous_curiosity_discover(seeds, max_depth=4)
        self.assertGreaterEqual(len(found), 2)
        for thm in found:
            self.assertLess(thm.rhs.size, thm.lhs.size)
            self.assertTrue(prover.kernel.verify(thm))
            prover.kernel.unroll_to_axioms(thm)

    def test_active_forgetting_enforces_strict_lemma_cap(self) -> None:
        th = build_group_theory()
        g = Genome(max_lemmas=5, use_active_forgetting=True)
        prover = LivingTheoremProver(th, g, seed=0)
        prover.train_curriculum(verify_unroll=False)
        learned_count = sum(not n.is_pinned for n in prover.cortex.rules.values())
        self.assertLessEqual(learned_count, 5)


if __name__ == "__main__":
    unittest.main()
