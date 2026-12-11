"""Unit tests for the trusted EquationalKernel (soundness, rejection of forged proofs, unrolling)."""

from __future__ import annotations

import unittest

from living_theorem import (
    ConditionalRule,
    Const,
    EquationalKernel,
    ProofStep,
    Var,
    VerificationError,
    add,
    build_group_theory,
    build_peano_induction_theory,
    e,
    inv,
    mul,
    succ,
    zero,
)


class TestEquationalKernelSoundness(unittest.TestCase):
    def setUp(self) -> None:
        self.theory = build_group_theory()
        self.kernel = EquationalKernel(self.theory.axioms)
        self.x = Var("x")
        self.y = Var("y")

    def test_valid_rewrite_and_certify(self) -> None:
        # Prove (x * e) * e = x in 2 steps of id_r
        lhs = mul(mul(self.x, e), e)
        mid = mul(self.x, e)
        steps = [
            ProofStep("id_r", 1, (0,), (("x", self.x),), mid),
            ProofStep("id_r", 1, (), (("x", self.x),), self.x),
        ]
        thm = self.kernel.certify("double_id_r", lhs, self.x, steps)
        self.assertTrue(self.kernel.verify(thm))
        unrolled = self.kernel.unroll_to_axioms(thm)
        self.assertEqual(len(unrolled), 2)

    def test_rejects_forged_step_result(self) -> None:
        lhs = mul(self.x, e)
        forged = [ProofStep("id_r", 1, (), (("x", self.x),), e)]  # claims x * e = e!
        with self.assertRaises(VerificationError):
            self.kernel.certify("bogus", lhs, e, forged)

    def test_rejects_uncertified_rule_name(self) -> None:
        lhs = mul(self.x, e)
        forged = [ProofStep("invented_magic_lemma", 1, (), (), self.x)]
        with self.assertRaises(VerificationError):
            self.kernel.certify("bogus2", lhs, self.x, forged)

    def test_rejects_mismatched_pattern_or_bad_position(self) -> None:
        # Try applying inv_r (x * inv(x) = e) to x * y
        lhs = mul(self.x, self.y)
        bad_sub = [ProofStep("inv_r", 1, (), (("x", self.x),), e)]
        with self.assertRaises(VerificationError):
            self.kernel.certify("bogus_match", lhs, e, bad_sub)

        bad_pos = [ProofStep("id_r", 1, (5,), (("x", self.x),), self.x)]
        with self.assertRaises(VerificationError):
            self.kernel.certify("bogus_pos", mul(self.x, e), self.x, bad_pos)

    def test_rejects_incomplete_proof_not_reaching_rhs(self) -> None:
        lhs = mul(mul(self.x, e), e)
        partial = [ProofStep("id_r", 1, (0,), (("x", self.x),), mul(self.x, e))]
        with self.assertRaises(VerificationError):
            self.kernel.certify("incomplete", lhs, self.x, partial)

    def test_rejects_unsound_conditional_rule_premise(self) -> None:
        cr = ConditionalRule("fake_cancel", ((mul(self.x, self.y), e),), self.x, self.y)
        self.kernel.register_conditional_rule(cr)
        # Missing or forged premise proof MUST be rejected!
        with self.assertRaises(VerificationError):
            self.kernel.certify_by_conditional(
                "bad_cond", "fake_cancel", {"x": self.x, "y": self.y}, [[]]
            )

    def test_rejects_circular_or_forged_structural_induction(self) -> None:
        th = build_peano_induction_theory()
        k = EquationalKernel(th.axioms)
        # Attempt to prove bogus theorem `x + 0 = 0` by illegally applying IH directly to S(sk)!
        bogus_lhs = add(self.x, zero)
        bogus_rhs = zero
        base_ok = [ProofStep("add_zero", 1, (), (("x", zero),), zero)]
        sk = Const("__ind_x")
        circular_step = [ProofStep("IH", 1, (), (), zero)]  # S(sk) + 0 does NOT match sk + 0!
        with self.assertRaises(VerificationError):
            k.certify_by_induction(
                "bogus_ind", bogus_lhs, bogus_rhs, "x", zero, "S", base_ok, circular_step
            )
        # Attempt to use IH inside base case MUST also be rejected!
        with self.assertRaises(VerificationError):
            k.certify_by_induction(
                "bogus_base_ih", bogus_lhs, bogus_rhs, "x", zero, "S", [ProofStep("IH", 1, (), (), zero)], []
            )


if __name__ == "__main__":
    unittest.main()
