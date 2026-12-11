"""End-to-end tests for LivingTheoremProver: Group Theory (16/16), Peano (6/6), curiosity, & forgetting."""

from __future__ import annotations

import unittest

from living_theorem import (
    Genome,
    LivingTheoremProver,
    Var,
    build_boolean_theory,
    build_group_theory,
    build_peano_theory,
    build_ring_theory,
    build_ski_theory,
    e,
    equation_key,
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

    def test_solves_all_15_ring_theory_theorems_including_rule_of_signs(self) -> None:
        th = build_ring_theory()
        g = Genome(max_search_steps=750, max_lemmas=26, max_lemma_size=16, max_term_size=26)
        prover = LivingTheoremProver(th, g, seed=0)
        attempts, _ = prover.train_curriculum(verify_unroll=True)
        self.assertEqual(sum(a.solved for a in attempts), len(th.goals))
        self.assertTrue(all(a.unroll_verified for a in attempts))
        self.assertIn("mul_zero_r", prover.proven_theorems)
        self.assertIn("neg_mul_neg", prover.proven_theorems)
        self.assertGreaterEqual(prover.proven_theorems["neg_mul_neg"].primitive_step_count, 20)

    def test_solves_boolean_algebra_including_double_negation_and_demorgan_laws(self) -> None:
        th = build_boolean_theory()
        g = Genome(max_search_steps=750, max_lemmas=26, max_lemma_size=16, max_term_size=26)
        prover = LivingTheoremProver(th, g, seed=0)
        attempts, _ = prover.train_curriculum(verify_unroll=True)
        solved_names = {a.goal_name for a in attempts if a.solved}
        self.assertGreaterEqual(len(solved_names), 21)
        for must_have in ("or_idemp", "absorb_or", "shannon_split", "double_not", "demorgan_or", "demorgan_and", "demorgan_triple"):
            self.assertIn(must_have, solved_names)
        self.assertTrue(all(a.unroll_verified for a in attempts if a.solved))

    def test_solves_all_11_ski_combinatory_logic_theorems(self) -> None:
        th = build_ski_theory()
        g = Genome(max_search_steps=750, max_lemmas=20, max_lemma_size=16, max_term_size=26)
        prover = LivingTheoremProver(th, g, seed=0)
        attempts, _ = prover.train_curriculum(verify_unroll=True)
        self.assertEqual(sum(a.solved for a in attempts), len(th.goals))
        self.assertIn("C_flip", prover.proven_theorems)

    def test_zero_goal_autonomous_discovery_rediscovers_group_laws(self) -> None:
        th = build_group_theory()
        prover = LivingTheoremProver(th, Genome(max_lemmas=20, max_lemma_size=12, max_term_size=19), seed=0)
        reports = prover.discover_from_axioms(
            generations=2,
            max_seed_size=5,
            max_anchor_size=5,
            anchor_expansions=28,
            seed_expansions=75,
            max_seeds_per_gen=40,
            max_discoveries_per_gen=6,
            verify_unroll=True,
        )
        all_keys = {equation_key(t.lhs, t.rhs) for r in reports for t in r.discovered}
        x = Var("x")
        self.assertIn(equation_key(mul(inv(x), x), e), all_keys)  # left_inv discovered with zero goals!
        self.assertIn(equation_key(mul(e, x), x), all_keys)       # left_id discovered with zero goals!
        self.assertIn(equation_key(inv(inv(x)), x), all_keys)     # double_inv discovered with zero goals!


if __name__ == "__main__":
    unittest.main()
