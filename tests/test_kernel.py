"""Unit tests for the trusted EquationalKernel (soundness, rejection of forged proofs, unrolling)."""

from __future__ import annotations

import unittest

from living_theorem import (
    App,
    ConditionalRule,
    Const,
    ConstructorSpec,
    DatatypeSchema,
    EquationalKernel,
    InductionCaseProof,
    ProofStep,
    Var,
    VerificationError,
    add,
    anti_unify,
    build_group_theory,
    build_peano_induction_theory,
    e,
    inv,
    lpo_greater,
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

    def test_lpo_ordering_and_plotkin_anti_unification(self) -> None:
        self.assertTrue(lpo_greater(inv(mul(self.x, self.y)), mul(inv(self.y), inv(self.x))))
        self.assertFalse(lpo_greater(mul(inv(self.y), inv(self.x)), inv(mul(self.x, self.y))))
        self.assertTrue(lpo_greater(mul(self.x, add(self.y, Var("z"))), add(mul(self.x, self.y), mul(self.x, Var("z")))))
        t1 = mul(inv(self.x), self.x)
        t2 = mul(inv(mul(self.y, Var("z"))), mul(self.y, Var("z")))
        lgg, s1, s2 = anti_unify(t1, t2)
        self.assertEqual(lgg.substitute(s1), t1)
        self.assertEqual(lgg.substitute(s2), t2)
        self.assertEqual(str(lgg), "x⁻¹ * x")

    def test_multi_constructor_bintree_2ih_induction_and_soundness_rejections(self) -> None:
        leaf = Const("leaf")
        node = lambda l, r: App("node", (l, r))
        mirror = lambda t: App("mirror", (t,))
        k = EquationalKernel([
            ("mirror_leaf", mirror(leaf), leaf),
            ("mirror_node", mirror(node(self.x, self.y)), node(mirror(self.y), mirror(self.x))),
        ])
        schema = DatatypeSchema("BinTree", (ConstructorSpec("leaf", ()), ConstructorSpec("node", (True, True))))
        t_v = Var("t")
        base_steps = (
            ProofStep("mirror_leaf", 1, (0,), (), mirror(leaf)),
            ProofStep("mirror_leaf", 1, (), (), leaf),
        )
        sk0, sk1 = Const("__ind_t_node_0"), Const("__ind_t_node_1")
        step_steps = (
            ProofStep("mirror_node", 1, (0,), (("x", sk0), ("y", sk1)), mirror(node(mirror(sk1), mirror(sk0)))),
            ProofStep("mirror_node", 1, (), (("x", mirror(sk1)), ("y", mirror(sk0))), node(mirror(mirror(sk0)), mirror(mirror(sk1)))),
            ProofStep("IH_0", 1, (0,), (), node(sk0, mirror(mirror(sk1)))),
            ProofStep("IH_1", 1, (1,), (), node(sk0, sk1)),
        )
        thm = k.certify_by_datatype_induction(
            "mirror_mirror",
            mirror(mirror(t_v)),
            t_v,
            "t",
            schema,
            [InductionCaseProof("leaf", (), base_steps), InductionCaseProof("node", (sk0.name, sk1.name), step_steps)],
        )
        self.assertTrue(k.verify(thm))
        # Missing a constructor branch MUST be rejected!
        with self.assertRaises(VerificationError):
            k.certify_by_datatype_induction(
                "missing_branch", mirror(mirror(t_v)), t_v, "t", schema, [InductionCaseProof("leaf", (), base_steps)]
            )
        # Schema with NO base constructor MUST be rejected!
        bad_schema = DatatypeSchema("NoBase", (ConstructorSpec("node", (True, True)),))
        with self.assertRaises(VerificationError):
            k.certify_by_datatype_induction(
                "unsound_no_base", mirror(mirror(t_v)), t_v, "t", bad_schema, [InductionCaseProof("node", (sk0.name, sk1.name), step_steps)]
            )


if __name__ == "__main__":
    unittest.main()
