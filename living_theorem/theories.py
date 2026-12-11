"""Bare-axiom mathematical theories and graded theorem-proving benchmark ladders.

Flagship theory: **Group Theory from ONLY 3 bare right-axioms** (zero pre-given theorems!):
  - `assoc`: (x * y) * z = x * (y * z)
  - `id_r` : x * e = x
  - `inv_r`: x * x⁻¹ = e

From ONLY those 3 axioms, LivingTheorem must discover, verify, and compress foundational
laws (left inverse, left identity, double inverse) and stack them during `sleep()` to solve
deep 30–90+ primitive-axiom-step theorems (socks-and-shoes, conjugate inverse, commutator inverse!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .kernel import App, ConditionalRule, Const, ConstructorSpec, DatatypeSchema, Term, Var

# Convenient term constructors
x, y, z, w = Var("x"), Var("y"), Var("z"), Var("w")
f_var, g_var, h_var = Var("f"), Var("g"), Var("h")
e = Const("e")
zero = Const("0")
one = Const("1")
S_comb = Const("S")
K_comb = Const("K")


def mul(a: Term, b: Term) -> Term:
    return App("mul", (a, b))


def inv(a: Term) -> Term:
    return App("inv", (a,))


def add(a: Term, b: Term) -> Term:
    return App("add", (a, b))


def neg(a: Term) -> Term:
    return App("neg", (a,))


def succ(a: Term) -> Term:
    return App("S", (a,))


def b_or(a: Term, b: Term) -> Term:
    return App("or", (a, b))


def b_and(a: Term, b: Term) -> Term:
    return App("and", (a, b))


def b_not(a: Term) -> Term:
    return App("not", (a,))


def ap(*terms: Term) -> Term:
    """Left-associative curried application for SKI combinatory logic: ap(S, x, y, z) = (((S x) y) z)."""
    if len(terms) < 2:
        raise ValueError("ap requires at least 2 terms")
    cur = terms[0]
    for nxt in terms[1:]:
        cur = App("ap", (cur, nxt))
    return cur


@dataclass(frozen=True)
class TheoremGoal:
    name: str
    lhs: Term
    rhs: Term
    tier: int                        # 1 = foundational, 2 = intermediate, 3 = classic, 4 = deep
    description: str


@dataclass(frozen=True)
class Theory:
    name: str
    axioms: Tuple[Tuple[str, Term, Term], ...]
    constants: Tuple[Const, ...]
    unary_ops: Tuple[str, ...]
    binary_ops: Tuple[str, ...]
    goals: Tuple[TheoremGoal, ...]
    conditional_rules: Tuple[ConditionalRule, ...] = ()
    induction_schema: Optional[Tuple[Const, str]] = None  # Legacy unary Nat induction (Const("0"), "S")
    datatype_schemas: Tuple[DatatypeSchema, ...] = ()     # Generalized multi-constructor schemas (Nat, List, BinTree, ...)


def build_group_theory() -> Theory:
    """Group Theory from ONLY 3 bare right-axioms + 16-theorem graded ladder (Tiers 1–4)."""
    axioms = (
        ("assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("id_r", mul(x, e), x),
        ("inv_r", mul(x, inv(x)), e),
    )

    goals = (
        # Tier 1: Foundational identities (2 to 11 bare-axiom steps)
        TheoremGoal(
            name="idemp_inv_prod",
            lhs=mul(mul(inv(x), x), mul(inv(x), x)),
            rhs=mul(inv(x), x),
            tier=1,
            description="Idempotence of (x⁻¹ * x): key stepping stone to Left Inverse",
        ),
        TheoremGoal(
            name="left_inv",
            lhs=mul(inv(x), x),
            rhs=e,
            tier=1,
            description="Left inverse law: x⁻¹ * x = e (11 bare-axiom steps from right axioms!)",
        ),
        TheoremGoal(
            name="left_id",
            lhs=mul(e, x),
            rhs=x,
            tier=1,
            description="Left identity law: e * x = x",
        ),
        TheoremGoal(
            name="inv_id",
            lhs=inv(e),
            rhs=e,
            tier=1,
            description="Inverse of identity: e⁻¹ = e",
        ),
        # Tier 2: Involution & Cancellation
        TheoremGoal(
            name="double_inv",
            lhs=inv(inv(x)),
            rhs=x,
            tier=2,
            description="Involution / double inverse: (x⁻¹)⁻¹ = x",
        ),
        TheoremGoal(
            name="cancel_r",
            lhs=mul(mul(x, y), inv(y)),
            rhs=x,
            tier=2,
            description="Right cancellation: (x * y) * y⁻¹ = x",
        ),
        TheoremGoal(
            name="cancel_l",
            lhs=mul(inv(x), mul(x, y)),
            rhs=y,
            tier=2,
            description="Left cancellation: x⁻¹ * (x * y) = y",
        ),
        TheoremGoal(
            name="cancel_l_inv",
            lhs=mul(x, mul(inv(x), y)),
            rhs=y,
            tier=2,
            description="Dual left cancellation: x * (x⁻¹ * y) = y",
        ),
        # Tier 3: Classic Group Identities
        TheoremGoal(
            name="inv_swap_cancel",
            lhs=mul(mul(x, y), mul(inv(y), inv(x))),
            rhs=e,
            tier=3,
            description="Right-inverse witness for (x * y): (x * y) * (y⁻¹ * x⁻¹) = e",
        ),
        TheoremGoal(
            name="socks_and_shoes",
            lhs=inv(mul(x, y)),
            rhs=mul(inv(y), inv(x)),
            tier=3,
            description="Anti-homomorphism (Socks-and-Shoes): (x * y)⁻¹ = y⁻¹ * x⁻¹",
        ),
        TheoremGoal(
            name="conjugate_id",
            lhs=mul(mul(x, e), inv(x)),
            rhs=e,
            tier=3,
            description="Conjugate of identity: (x * e) * x⁻¹ = e",
        ),
        TheoremGoal(
            name="sandwich_cancel",
            lhs=mul(mul(x, y), mul(inv(y), z)),
            rhs=mul(x, z),
            tier=3,
            description="Interior inverse cancellation: (x * y) * (y⁻¹ * z) = x * z",
        ),
        # Tier 4: Deep Multi-Factor, Conjugate, & Commutator Laws (40–90+ bare axiom steps!)
        TheoremGoal(
            name="triple_inv",
            lhs=inv(mul(mul(x, y), z)),
            rhs=mul(inv(z), mul(inv(y), inv(x))),
            tier=4,
            description="Triple product inverse: ((x * y) * z)⁻¹ = z⁻¹ * (y⁻¹ * x⁻¹)",
        ),
        TheoremGoal(
            name="conjugate_inv",
            lhs=inv(mul(mul(x, y), inv(x))),
            rhs=mul(mul(x, inv(y)), inv(x)),
            tier=4,
            description="Inverse of conjugate: ((x * y) * x⁻¹)⁻¹ = (x * y⁻¹) * x⁻¹",
        ),
        TheoremGoal(
            name="conjugate_mul",
            lhs=mul(mul(mul(x, y), inv(x)), mul(mul(x, z), inv(x))),
            rhs=mul(mul(x, mul(y, z)), inv(x)),
            tier=4,
            description="Conjugation homomorphism: (x*y*x⁻¹)*(x*z*x⁻¹) = x*(y*z)*x⁻¹",
        ),
        TheoremGoal(
            name="commutator_inv",
            lhs=inv(mul(mul(x, y), mul(inv(x), inv(y)))),
            rhs=mul(mul(y, x), mul(inv(y), inv(x))),
            tier=4,
            description="Commutator inverse: [x, y]⁻¹ = [y, x]",
        ),
    )

    return Theory(
        name="GroupTheory",
        axioms=axioms,
        constants=(e,),
        unary_ops=("inv",),
        binary_ops=("mul",),
        goals=goals,
    )


def build_peano_theory() -> Theory:
    """Peano Addition + Associativity theory (proves theory-agnostic generality of LivingTheorem)."""
    axioms = (
        ("add_zero", add(x, zero), x),
        ("add_succ", add(x, succ(y)), succ(add(x, y))),
        ("add_assoc", add(add(x, y), z), add(x, add(y, z))),
    )
    one = succ(zero)
    two = succ(one)
    three = succ(two)
    goals = (
        TheoremGoal("one_plus_one", add(one, one), two, 1, "1 + 1 = 2 from Peano axioms"),
        TheoremGoal("add_one_r", add(x, one), succ(x), 1, "x + 1 = S(x)"),
        TheoremGoal("add_two_r", add(x, two), succ(succ(x)), 2, "x + 2 = S(S(x))"),
        TheoremGoal("two_plus_one", add(two, one), three, 2, "2 + 1 = 3"),
        TheoremGoal("x_plus_zero_plus_one", add(add(x, zero), one), succ(x), 2, "(x + 0) + 1 = S(x)"),
        TheoremGoal("nested_plus_two", add(add(x, one), one), succ(succ(x)), 3, "(x + 1) + 1 = S(S(x))"),
    )
    return Theory(
        name="PeanoAddition",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("S",),
        binary_ops=("add",),
        goals=goals,
    )


def build_boolean_theory() -> Theory:
    """Boolean Algebra from bare Huntington/TPTP axioms (NO idempotence, domination, absorption,
    Shannon expansion, double negation, or De Morgan's laws given as axioms!) -> 22 classic theorems."""
    axioms = (
        ("or_comm", b_or(x, y), b_or(y, x)),
        ("and_comm", b_and(x, y), b_and(y, x)),
        ("or_assoc", b_or(b_or(x, y), z), b_or(x, b_or(y, z))),
        ("and_assoc", b_and(b_and(x, y), z), b_and(x, b_and(y, z))),
        ("distrib_or", b_or(x, b_and(y, z)), b_and(b_or(x, y), b_or(x, z))),
        ("distrib_and", b_and(x, b_or(y, z)), b_or(b_and(x, y), b_and(x, z))),
        ("or_id", b_or(x, zero), x),
        ("and_id", b_and(x, one), x),
        ("or_comp", b_or(x, b_not(x)), one),
        ("and_comp", b_and(x, b_not(x)), zero),
    )

    goals = (
        # Tier 1: Idempotence & Domination (Annihilation)
        TheoremGoal("or_idemp", b_or(x, x), x, 1, "Idempotence of OR: x ∨ x = x"),
        TheoremGoal("and_idemp", b_and(x, x), x, 1, "Idempotence of AND: x ∧ x = x"),
        TheoremGoal("or_dom", b_or(x, one), one, 1, "Domination of OR: x ∨ 1 = 1"),
        TheoremGoal("and_dom", b_and(x, zero), zero, 1, "Domination of AND: x ∧ 0 = 0"),
        # Tier 2: Absorption, Constants, Shannon Expansion, & Complement Elimination
        TheoremGoal("absorb_or", b_or(x, b_and(x, y)), x, 2, "Absorption law (OR): x ∨ (x ∧ y) = x"),
        TheoremGoal("absorb_and", b_and(x, b_or(x, y)), x, 2, "Absorption law (AND): x ∧ (x ∨ y) = x"),
        TheoremGoal("not_zero", b_not(zero), one, 2, "Complement of 0: ¬0 = 1"),
        TheoremGoal("not_one", b_not(one), zero, 2, "Complement of 1: ¬1 = 0"),
        TheoremGoal(
            "shannon_split",
            b_or(b_and(x, y), b_and(b_not(x), y)),
            y,
            2,
            "Shannon expansion: (x ∧ y) ∨ (¬x ∧ y) = y",
        ),
        TheoremGoal(
            "elim_or_l",
            b_or(b_not(x), b_and(x, y)),
            b_or(b_not(x), y),
            2,
            "Complement elimination (OR): ¬x ∨ (x ∧ y) = ¬x ∨ y",
        ),
        TheoremGoal(
            "elim_and_l",
            b_and(b_not(x), b_or(x, y)),
            b_and(b_not(x), y),
            2,
            "Complement elimination (AND): ¬x ∧ (x ∨ y) = ¬x ∧ y",
        ),
        # Tier 3: Double Negation, Redundancy Elimination & De Morgan Complement / Order Lemmas
        TheoremGoal("double_not", b_not(b_not(x)), x, 3, "Double negation / Involution: ¬¬x = x"),
        TheoremGoal("elim_or", b_or(x, b_and(b_not(x), y)), b_or(x, y), 3, "Elimination law: x ∨ (¬x ∧ y) = x ∨ y"),
        TheoremGoal("elim_and", b_and(x, b_or(b_not(x), y)), b_and(x, y), 3, "Dual elimination: x ∧ (¬x ∨ y) = x ∧ y"),
        TheoremGoal(
            "dm_or_sum",
            b_or(b_or(x, y), b_and(b_not(x), b_not(y))),
            one,
            3,
            "De Morgan complement witness 1: (x ∨ y) ∨ (¬x ∧ ¬y) = 1",
        ),
        TheoremGoal(
            "dm_or_prod",
            b_and(b_or(x, y), b_and(b_not(x), b_not(y))),
            zero,
            3,
            "De Morgan complement witness 2: (x ∨ y) ∧ (¬x ∧ ¬y) = 0",
        ),
        TheoremGoal(
            "dm_le_l",
            b_and(b_not(b_or(x, y)), b_and(b_not(x), b_not(y))),
            b_not(b_or(x, y)),
            3,
            "De Morgan half-order 1: ¬(x ∨ y) ≤ ¬x ∧ ¬y",
        ),
        TheoremGoal(
            "dm_le_r",
            b_and(b_not(b_or(x, y)), b_and(b_not(x), b_not(y))),
            b_and(b_not(x), b_not(y)),
            3,
            "De Morgan half-order 2: ¬x ∧ ¬y ≤ ¬(x ∨ y)",
        ),
        # Tier 4: De Morgan's Laws, Triple De Morgan, & Blake's Consensus Challenge
        TheoremGoal(
            "demorgan_or",
            b_not(b_or(x, y)),
            b_and(b_not(x), b_not(y)),
            4,
            "De Morgan's First Law: ¬(x ∨ y) = ¬x ∧ ¬y",
        ),
        TheoremGoal(
            "demorgan_and",
            b_not(b_and(x, y)),
            b_or(b_not(x), b_not(y)),
            4,
            "De Morgan's Second Law: ¬(x ∧ y) = ¬x ∨ ¬y",
        ),
        TheoremGoal(
            "demorgan_triple",
            b_not(b_or(b_or(x, y), z)),
            b_and(b_and(b_not(x), b_not(y)), b_not(z)),
            4,
            "Triple De Morgan: ¬((x ∨ y) ∨ z) = (¬x ∧ ¬y) ∧ ¬z",
        ),
        TheoremGoal(
            "consensus",
            b_or(b_or(b_and(x, y), b_and(b_not(x), z)), b_and(y, z)),
            b_or(b_and(x, y), b_and(b_not(x), z)),
            4,
            "Blake's Consensus Theorem: (x∧y) ∨ (¬x∧z) ∨ (y∧z) = (x∧y) ∨ (¬x∧z)",
        ),
    )

    return Theory(
        name="BooleanAlgebra",
        axioms=axioms,
        constants=(zero, one),
        unary_ops=("not",),
        binary_ops=("or", "and"),
        goals=goals,
    )


def build_ring_theory() -> Theory:
    """Ring Theory from 7 bare Ring axioms (NO x*0=0, NO sign rules, NO double negation!)
    -> proves zero annihilation, sign extraction, and (-x) * (-y) = x * y."""
    axioms = (
        ("add_assoc", add(add(x, y), z), add(x, add(y, z))),
        ("add_comm", add(x, y), add(y, x)),
        ("add_id_r", add(x, zero), x),
        ("add_inv_r", add(x, neg(x)), zero),
        ("mul_assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("distrib_l", mul(x, add(y, z)), add(mul(x, y), mul(x, z))),
        ("distrib_r", mul(add(x, y), z), add(mul(x, z), mul(y, z))),
    )

    goals = (
        # Tier 1: Additive Group Laws
        TheoremGoal("add_id_l", add(zero, x), x, 1, "Left additive identity: 0 + x = x"),
        TheoremGoal("add_inv_l", add(neg(x), x), zero, 1, "Left additive inverse: (-x) + x = 0"),
        TheoremGoal("neg_zero", neg(zero), zero, 1, "Negation of zero: -0 = 0"),
        TheoremGoal("double_neg", neg(neg(x)), x, 1, "Double negation: -(-x) = x"),
        # Tier 2: Additive Cancellation & Zero Multiplication
        TheoremGoal("add_cancel_r", add(add(x, y), neg(y)), x, 2, "Right additive cancellation: (x + y) + (-y) = x"),
        TheoremGoal("add_cancel_l", add(neg(x), add(x, y)), y, 2, "Left additive cancellation: (-x) + (x + y) = y"),
        TheoremGoal("mul_zero_r", mul(x, zero), zero, 2, "Right zero annihilation: x * 0 = 0"),
        TheoremGoal("mul_zero_l", mul(zero, x), zero, 2, "Left zero annihilation: 0 * x = 0"),
        # Tier 3: Negation Distribution & Sign Extraction
        TheoremGoal("neg_add", neg(add(x, y)), add(neg(x), neg(y)), 3, "Negation of sum: -(x + y) = (-x) + (-y)"),
        TheoremGoal("mul_neg_r", mul(x, neg(y)), neg(mul(x, y)), 3, "Right sign extraction: x * (-y) = -(x * y)"),
        TheoremGoal("mul_neg_l", mul(neg(x), y), neg(mul(x, y)), 3, "Left sign extraction: (-x) * y = -(x * y)"),
        # Tier 4: Negative * Negative = Positive & Subtraction Distributivity
        TheoremGoal("neg_mul_neg", mul(neg(x), neg(y)), mul(x, y), 4, "Rule of signs: (-x) * (-y) = x * y"),
        TheoremGoal(
            "distrib_sub_l",
            mul(x, add(y, neg(z))),
            add(mul(x, y), neg(mul(x, z))),
            4,
            "Left distributivity over subtraction: x * (y + (-z)) = (x * y) + -(x * z)",
        ),
        TheoremGoal(
            "distrib_sub_r",
            mul(add(x, neg(y)), z),
            add(mul(x, z), neg(mul(y, z))),
            4,
            "Right distributivity over subtraction: (x + (-y)) * z = (x * z) + -(y * z)",
        ),
        TheoremGoal(
            "neg_distrib_sub",
            mul(neg(x), add(y, neg(z))),
            add(neg(mul(x, y)), mul(x, z)),
            4,
            "Signed subtraction distribution: (-x) * (y + (-z)) = -(x * y) + (x * z)",
        ),
    )

    return Theory(
        name="RingTheory",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("neg",),
        binary_ops=("add", "mul"),
        goals=goals,
    )


def build_ski_theory() -> Theory:
    """SKI Combinatory Logic from ONLY Schönfinkel/Curry's 2 bare axioms (S and K)
    -> proves Identity (I), False (KI), Composition (B), Mockingbird (M), Thrush (T), & Flip (C)!"""
    axioms = (
        ("K_ax", ap(K_comb, x, y), x),
        ("S_ax", ap(S_comb, x, y, z), ap(ap(x, z), ap(y, z))),
    )

    I_term = ap(S_comb, K_comb, K_comb)
    B_term = ap(S_comb, ap(K_comb, S_comb), K_comb)
    M_term = ap(S_comb, I_term, I_term)
    T_term = ap(B_term, ap(S_comb, I_term), K_comb)
    C_term = ap(S_comb, ap(S_comb, ap(K_comb, B_term), S_comb), ap(K_comb, K_comb))

    goals = (
        # Tier 1: Identity & Projection Combinators
        TheoremGoal("I_comb", ap(I_term, x), x, 1, "Identity combinator: S K K x = x"),
        TheoremGoal("I_alt", ap(S_comb, K_comb, S_comb, x), x, 1, "Alternative identity: S K S x = x"),
        TheoremGoal("KI_false", ap(K_comb, I_term, x, y), y, 1, "Church FALSE / 2nd projection: K I x y = y"),
        TheoremGoal("SK_false", ap(S_comb, K_comb, x, y), y, 1, "Direct 2nd projection: S K x y = y"),
        # Tier 2: Composition & Self-Application
        TheoremGoal("B_compose", ap(B_term, f_var, g_var, x), ap(f_var, ap(g_var, x)), 2, "Bluebird composition: B f g x = f (g x)"),
        TheoremGoal("M_mockingbird", ap(M_term, x), ap(x, x), 2, "Mockingbird self-application: M x = x x"),
        TheoremGoal("eta_const", ap(S_comb, ap(K_comb, f_var), I_term, x), ap(f_var, x), 2, "Combinator eta-law: S (K f) I x = f x"),
        # Tier 3: Higher-Order Function Combinators (Thrush, Church 2, Triple Compose, Flip)
        TheoremGoal("T_thrush", ap(T_term, x, f_var), ap(f_var, x), 3, "Thrush reverse-apply: T x f = f x"),
        TheoremGoal("church_two", ap(B_term, f_var, f_var, x), ap(f_var, ap(f_var, x)), 3, "Church numeral 2: B f f x = f (f x)"),
        TheoremGoal(
            "triple_compose",
            ap(B_term, f_var, ap(B_term, g_var, h_var), x),
            ap(f_var, ap(g_var, ap(h_var, x))),
            4,
            "Triple function composition: B f (B g h) x = f (g (h x))",
        ),
        TheoremGoal(
            "C_flip",
            ap(C_term, f_var, x, y),
            ap(f_var, y, x),
            4,
            "Cardinal / Haskell flip combinator: C f x y = f y x",
        ),
    )

    return Theory(
        name="SKICombinatoryLogic",
        axioms=axioms,
        constants=(S_comb, K_comb),
        unary_ops=(),
        binary_ops=("ap",),
        goals=goals,
    )


def build_peano_induction_theory() -> Theory:
    """The Natural Number Game: ONLY 4 bare Peano Arithmetic axioms (+ structural induction on 0, S)
    -> proves add_assoc, add_comm, mul_distrib_l, mul_comm, and mul_assoc from scratch!"""
    axioms = (
        ("add_zero", add(x, zero), x),
        ("add_succ", add(x, succ(y)), succ(add(x, y))),
        ("mul_zero", mul(x, zero), zero),
        ("mul_succ", mul(x, succ(y)), add(mul(x, y), x)),
    )
    one_p = succ(zero)
    goals = (
        # Tier 1: Addition World (Natural Number Game!)
        TheoremGoal("zero_add", add(zero, x), x, 1, "0 + x = x (by induction on x)"),
        TheoremGoal("succ_add", add(succ(x), y), succ(add(x, y)), 1, "S(x) + y = S(x + y) (by induction on y)"),
        TheoremGoal("add_assoc", add(add(x, y), z), add(x, add(y, z)), 1, "(x + y) + z = x + (y + z) (by induction on z)"),
        TheoremGoal("add_comm", add(x, y), add(y, x), 2, "x + y = y + x (by induction on y)"),
        TheoremGoal("add_right_comm", add(add(x, y), z), add(add(x, z), y), 2, "(x + y) + z = (x + z) + y"),
        # Tier 2: Multiplication World
        TheoremGoal("zero_mul", mul(zero, x), zero, 2, "0 * x = 0 (by induction on x)"),
        TheoremGoal("mul_one", mul(x, one_p), x, 2, "x * S(0) = x"),
        TheoremGoal("one_mul", mul(one_p, x), x, 2, "S(0) * x = x (by induction on x)"),
        # Tier 3: Distributivity, Commutativity, & Associativity of Multiplication!
        TheoremGoal(
            "mul_distrib_l",
            mul(x, add(y, z)),
            add(mul(x, y), mul(x, z)),
            3,
            "Left distributivity: x * (y + z) = (x * y) + (x * z)",
        ),
        TheoremGoal(
            "succ_mul",
            mul(succ(x), y),
            add(mul(x, y), y),
            3,
            "S(x) * y = (x * y) + y (by induction on y)",
        ),
        TheoremGoal("mul_comm", mul(x, y), mul(y, x), 4, "Commutativity of multiplication: x * y = y * x"),
        TheoremGoal(
            "mul_assoc",
            mul(mul(x, y), z),
            mul(x, mul(y, z)),
            4,
            "Associativity of multiplication: (x * y) * z = x * (y * z)",
        ),
    )
    return Theory(
        name="PeanoNaturalNumberGame",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("S",),
        binary_ops=("add", "mul"),
        goals=goals,
        induction_schema=(zero, "S"),
    )
