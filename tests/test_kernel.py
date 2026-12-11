"""Unit tests for the trusted EquationalKernel (soundness, rejection of forged proofs, unrolling)."""

from __future__ import annotations

import unittest

from living_theorem import (
    EquationalKernel,
    ProofStep,
    Var,
    VerificationError,
    build_group_theory,
    e,
    inv,
    mul,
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


if __name__ == "__main__":
    unittest.main()
