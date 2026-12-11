"""Classic Standard TPTP Automated-Theorem-Proving Benchmark Problems.

All problems are formalized strictly from their canonical bare axioms (zero shortcuts):
  1. TPTP `GRP002-1`: In any group where `x * x = e` (exponent 2), prove `x * y = y * x` (Abelian!).
  2. TPTP `RNG001-1` (Boolean Ring Theorem): In any ring where `x * x = x`, prove:
       - Characteristic 2 (`x + x = 0`),
       - Self-inverse (`-x = x`),
       - Commutativity (`x * y = y * x`) — every Boolean ring is commutative!
  3. TPTP `BOO001-1` (Horn Conditional Boolean Algebra): Bare Boolean axioms + Horn Complement
     Uniqueness `(x ∨ y = 1 ∧ x ∧ y = 0) ⇒ y = ¬x` -> direct conditional proofs of Double Negation
     and both De Morgan's Laws!
  4. TPTP `LAT001-1` (Lattice Theory): Bare Lattice axioms (comm, assoc, absorption) -> prove
     Idempotence (`x ∨ x = x`, `x ∧ x = x`) and dual absorption identities!
"""

from __future__ import annotations

from .kernel import App, ConditionalRule
from .theories import (
    TheoremGoal,
    Theory,
    add,
    b_and,
    b_not,
    b_or,
    e,
    inv,
    mul,
    neg,
    one,
    x,
    y,
    z,
    zero,
)


def build_tptp_grp002() -> Theory:
    """TPTP GRP002-1: Every group of exponent 2 (`x * x = e`) is Abelian (`x * y = y * x`)."""
    axioms = (
        ("assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("id_r", mul(x, e), x),
        ("inv_r", mul(x, inv(x)), e),
        ("exp2", mul(x, x), e),
    )
    goals = (
        TheoremGoal("left_id", mul(e, x), x, 1, "Left identity: e * x = x"),
        TheoremGoal("inv_self", inv(x), x, 1, "Every element is its own inverse: x⁻¹ = x"),
        TheoremGoal("cancel_r_exp2", mul(mul(x, y), y), x, 2, "Right cancellation via exp2: (x * y) * y = x"),
        TheoremGoal("cancel_l_exp2", mul(x, mul(x, y)), y, 2, "Left cancellation via exp2: x * (x * y) = y"),
        TheoremGoal("tptp_grp002_abelian", mul(x, y), mul(y, x), 3, "TPTP GRP002-1: x * y = y * x (Abelian!)"),
    )
    return Theory(
        name="TPTP_GRP002_Exp2Abelian",
        axioms=axioms,
        constants=(e,),
        unary_ops=("inv",),
        binary_ops=("mul",),
        goals=goals,
    )


def build_tptp_rng001() -> Theory:
    """TPTP RNG001-1 (Boolean Ring Theorem): In any ring where `x * x = x`, prove `x + x = 0`
    and `x * y = y * x` (every Boolean ring is commutative!)."""
    axioms = (
        ("add_assoc", add(add(x, y), z), add(x, add(y, z))),
        ("add_comm", add(x, y), add(y, x)),
        ("add_id_r", add(x, zero), x),
        ("add_inv_r", add(x, neg(x)), zero),
        ("mul_assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("distrib_l", mul(x, add(y, z)), add(mul(x, y), mul(x, z))),
        ("distrib_r", mul(add(x, y), z), add(mul(x, z), mul(y, z))),
        ("bool_idemp", mul(x, x), x),
    )
    goals = (
        # Tier 1: Additive cancellation & expanding (x + y) * (x + y)
        TheoremGoal("add_id_l", add(zero, x), x, 1, "0 + x = x"),
        TheoremGoal("add_inv_l", add(neg(x), x), zero, 1, "-x + x = 0"),
        TheoremGoal("add_cancel_r", add(add(x, y), neg(y)), x, 1, "(x + y) + -y = x"),
        TheoremGoal("add_cancel_l", add(neg(x), add(x, y)), y, 1, "-x + (x + y) = y"),
        TheoremGoal(
            "sq_sum_expand",
            add(add(x, y), add(mul(x, y), mul(y, x))),
            add(x, y),
            2,
            "From (x+y)*(x+y) = x+y: (x + y) + (x*y + y*x) = x + y",
        ),
        TheoremGoal(
            "xy_plus_yx_zero",
            add(mul(x, y), mul(y, x)),
            zero,
            2,
            "Anti-commutativity in Boolean rings: (x * y) + (y * x) = 0",
        ),
        # Tier 3: Characteristic 2, Self-Inverse, & Commutativity!
        TheoremGoal("bool_ring_char2", add(x, x), zero, 3, "Characteristic 2: x + x = 0"),
        TheoremGoal("bool_ring_neg_self", neg(x), x, 3, "Self-inverse: -x = x"),
        TheoremGoal("tptp_rng001_comm", mul(x, y), mul(y, x), 4, "TPTP RNG001-1: x * y = y * x (Commutative!)"),
    )
    return Theory(
        name="TPTP_RNG001_BooleanRingComm",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("neg",),
        binary_ops=("add", "mul"),
        goals=goals,
    )


def build_tptp_boo001_conditional() -> Theory:
    """TPTP BOO001-1 with Horn Conditional Complement Uniqueness:
    `(x ∨ y = 1 ∧ x ∧ y = 0) ⇒ y = ¬x` -> direct Horn deductions of Double Negation & De Morgan!"""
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
    cond_rules = (
        ConditionalRule(
            name="comp_unique",
            premises=(
                (b_or(x, y), one),
                (b_and(x, y), zero),
            ),
            lhs=y,
            rhs=b_not(x),
        ),
    )
    goals = (
        TheoremGoal("or_dom", b_or(x, one), one, 1, "x ∨ 1 = 1"),
        TheoremGoal("and_dom", b_and(x, zero), zero, 1, "x ∧ 0 = 0"),
        TheoremGoal("elim_or_l", b_or(b_not(x), b_and(x, y)), b_or(b_not(x), y), 1, "¬x ∨ (x ∧ y) = ¬x ∨ y"),
        TheoremGoal("elim_and_l", b_and(b_not(x), b_or(x, y)), b_and(b_not(x), y), 1, "¬x ∧ (x ∨ y) = ¬x ∧ y"),
        TheoremGoal("double_not_horn", b_not(b_not(x)), x, 2, "Double Negation via Horn complement uniqueness"),
        TheoremGoal("demorgan_or_horn", b_not(b_or(x, y)), b_and(b_not(x), b_not(y)), 3, "De Morgan 1 via Horn rule"),
        TheoremGoal("demorgan_and_horn", b_not(b_and(x, y)), b_or(b_not(x), b_not(y)), 3, "De Morgan 2 via Horn rule"),
    )
    return Theory(
        name="TPTP_BOO001_HornBoolean",
        axioms=axioms,
        constants=(zero, one),
        unary_ops=("not",),
        binary_ops=("or", "and"),
        goals=goals,
        conditional_rules=cond_rules,
    )


def build_tptp_lat001() -> Theory:
    """TPTP LAT001-1 (Lattice Theory): From ONLY Commutativity, Associativity, & Absorption,
    prove Idempotence (`x ∨ x = x`, `x ∧ x = x`) and dual lattice simplifications."""
    axioms = (
        ("join_comm", b_or(x, y), b_or(y, x)),
        ("meet_comm", b_and(x, y), b_and(y, x)),
        ("join_assoc", b_or(b_or(x, y), z), b_or(x, b_or(y, z))),
        ("meet_assoc", b_and(b_and(x, y), z), b_and(x, b_and(y, z))),
        ("absorb_join", b_or(x, b_and(x, y)), x),
        ("absorb_meet", b_and(x, b_or(x, y)), x),
    )
    goals = (
        TheoremGoal("lat_join_idemp", b_or(x, x), x, 1, "Lattice join idempotence: x ∨ x = x"),
        TheoremGoal("lat_meet_idemp", b_and(x, x), x, 1, "Lattice meet idempotence: x ∧ x = x"),
        TheoremGoal("lat_absorb_r", b_or(b_and(y, x), x), x, 2, "Commuted join absorption: (y ∧ x) ∨ x = x"),
        TheoremGoal("lat_join_nested", b_or(x, b_or(x, y)), b_or(x, y), 2, "Nested join collapse: x ∨ (x ∨ y) = x ∨ y"),
        TheoremGoal("lat_meet_nested", b_and(x, b_and(x, y)), b_and(x, y), 2, "Nested meet collapse: x ∧ (x ∧ y) = x ∧ y"),
    )
    return Theory(
        name="TPTP_LAT001_Lattice",
        axioms=axioms,
        constants=(),
        unary_ops=(),
        binary_ops=("or", "and"),
        goals=goals,
    )


def build_tptp_tarski_single_axiom() -> Theory:
    """Tarski (1938) Single-Axiom Abelian Group (TPTP GRP-style minimal single axiom!):
    ONLY ONE axiom `x / (y / (z / (x / y))) = z` (zero constants, zero 0, zero unary ops!)
    -> proves right zero `x / (y / y) = x`, uniqueness of zero `x / x = y / y`, double-difference
    involution `x / (x / y) = y`, and Abelian swap `(x / y) / z = (x / z) / y`!"""
    rdiv = lambda a, b: App("rdiv", (a, b))
    axioms = (
        ("tarski", rdiv(x, rdiv(y, rdiv(z, rdiv(x, y)))), z),
    )
    goals = (
        TheoremGoal("tarski_right_cancel", rdiv(rdiv(x, y), rdiv(z, y)), rdiv(x, z), 1, "(x / y) / (z / y) = x / z"),
        TheoremGoal("tarski_involution", rdiv(x, rdiv(x, y)), y, 1, "Double subtraction involution: x / (x / y) = y"),
        TheoremGoal("tarski_id_r", rdiv(x, rdiv(y, y)), x, 2, "Right zero identity: x / (y / y) = x"),
        TheoremGoal("tarski_self_eq", rdiv(x, x), rdiv(y, y), 2, "Uniqueness of zero: x / x = y / y"),
        TheoremGoal("tarski_swap", rdiv(rdiv(x, y), z), rdiv(rdiv(x, z), y), 3, "Abelian swap law: (x / y) / z = (x / z) / y"),
    )
    return Theory(
        name="TPTP_Tarski1938_1Axiom",
        axioms=axioms,
        constants=(),
        unary_ops=(),
        binary_ops=("rdiv",),
        goals=goals,
    )
