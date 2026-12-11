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
from typing import Dict, List, Tuple

from .kernel import App, Const, Term, Var

# Convenient term constructors
x, y, z, w = Var("x"), Var("y"), Var("z"), Var("w")
e = Const("e")
zero = Const("0")


def mul(a: Term, b: Term) -> Term:
    return App("mul", (a, b))


def inv(a: Term) -> Term:
    return App("inv", (a,))


def add(a: Term, b: Term) -> Term:
    return App("add", (a, b))


def succ(a: Term) -> Term:
    return App("S", (a,))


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
