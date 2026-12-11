"""Extended Real Mathematical & Computer Science Axiom Domains (10 Additional Theories).

Covers:
  1. Functional List Algebra         (List + Nat multi-datatype induction + auto-conjecturing!)
  2. Binary Tree Algebra             (2-IH branching BinTree + List + Nat induction!)
  3. Peano Exponentiation World      (Lean Natural Number Game Power World: x^(y+z), (x*y)^z, (x^y)^z!)
  4. Huntington 1933 Boolean Algebra (ONLY 3 bare axioms: comm, assoc, Huntington's axiom!)
  5. Commutative Rings & Polynomials (Binomial square & Difference of squares from bare axioms!)
  6. Involutive Monoids / Star-Algs  (Matrix transpose / Gram-matrix Hermitian laws!)
  7. Category Theory & Monads        (Mac Lane Monad axioms -> Kleisli identity & associativity!)
  8. Kleene Algebra / Regular Exprs  (Idempotent semiring + Kleene star regex identities!)
  9. Quasigroups & Loops             (Non-associative Latin-square division algebra!)
 10. Unified 36-Axiom Mega-Theory    (6 disjoint domains simultaneously in ONE single brain!)
"""

from __future__ import annotations

from .kernel import App, Const, ConstructorSpec, DatatypeSchema, Term, Var
from .theories import (
    TheoremGoal,
    Theory,
    add,
    ap,
    b_and,
    b_not,
    b_or,
    e,
    f_var,
    g_var,
    h_var,
    inv,
    mul,
    neg,
    one,
    succ,
    w,
    x,
    y,
    z,
    zero,
    K_comb,
    S_comb,
)

# Domain-specific term constructors
xs, ys, zs = Var("xs"), Var("ys"), Var("zs")
t_var, l_var, r_var = Var("t"), Var("l"), Var("r")
nil = Const("nil")
leaf = Const("leaf")
id_c = Const("id")
unit_c = Const("unit")
join_c = Const("join")


def cons(a: Term, b: Term) -> Term:
    return App("cons", (a, b))


def append(a: Term, b: Term) -> Term:
    return App("append", (a, b))


def rev(a: Term) -> Term:
    return App("rev", (a,))


def list_len(a: Term) -> Term:
    return App("len", (a,))


def lmap(f: Term, a: Term) -> Term:
    return App("map", (f, a))


def node(v: Term, l: Term, r: Term) -> Term:
    return App("node", (v, l, r))


def mirror(t: Term) -> Term:
    return App("mirror", (t,))


def tree_size(t: Term) -> Term:
    return App("size", (t,))


def inorder(t: Term) -> Term:
    return App("inorder", (t,))


def power(a: Term, b: Term) -> Term:
    return App("pow", (a, b))


def dag(a: Term) -> Term:
    return App("dag", (a,))


def comp(a: Term, b: Term) -> Term:
    return App("comp", (a, b))


def fmap(a: Term) -> Term:
    return App("fmap", (a,))


def star(a: Term) -> Term:
    return App("star", (a,))


def ldiv(a: Term, b: Term) -> Term:
    return App("ldiv", (a, b))


def rdiv(a: Term, b: Term) -> Term:
    return App("rdiv", (a, b))


NAT_SCHEMA = DatatypeSchema("Nat", (ConstructorSpec("0", ()), ConstructorSpec("S", (True,))))
LIST_SCHEMA = DatatypeSchema("List", (ConstructorSpec("nil", ()), ConstructorSpec("cons", (False, True))))
BINTREE_SCHEMA = DatatypeSchema(
    "BinTree",
    (ConstructorSpec("leaf", ()), ConstructorSpec("node", (False, True, True))),
)


def build_list_algebra_theory() -> Theory:
    """Functional List Algebra from bare recursive definitions (`nil`, `cons`, `append`, `rev`, `len`, `map`).
    Notice `rev(rev(xs)) = xs` has NO hand-given `rev_snoc` helper — solved via autonomous conjecturing!"""
    axioms = (
        ("app_nil", append(nil, ys), ys),
        ("app_cons", append(cons(x, xs), ys), cons(x, append(xs, ys))),
        ("rev_nil", rev(nil), nil),
        ("rev_cons", rev(cons(x, xs)), append(rev(xs), cons(x, nil))),
        ("len_nil", list_len(nil), zero),
        ("len_cons", list_len(cons(x, xs)), succ(list_len(xs))),
        ("add_zero", add(x, zero), x),
        ("add_succ", add(x, succ(y)), succ(add(x, y))),
        ("map_nil", lmap(f_var, nil), nil),
        ("map_cons", lmap(f_var, cons(x, xs)), cons(App("ap", (f_var, x)), lmap(f_var, xs))),
    )
    goals = (
        # Tier 1: Basic Nat & List Structural Laws
        TheoremGoal("zero_add", add(zero, x), x, 1, "0 + x = x"),
        TheoremGoal("succ_add", add(succ(x), y), succ(add(x, y)), 1, "S(x) + y = S(x + y)"),
        TheoremGoal("app_nil_r", append(xs, nil), xs, 1, "Right identity of append: xs ++ nil = xs"),
        TheoremGoal("app_assoc", append(append(xs, ys), zs), append(xs, append(ys, zs)), 1, "Associativity of append"),
        # Tier 2: Map, Length, & Cold Reverse Involution (auto-conjectures rev_snoc!)
        TheoremGoal("add_comm", add(x, y), add(y, x), 2, "x + y = y + x"),
        TheoremGoal(
            "map_append",
            lmap(f_var, append(xs, ys)),
            append(lmap(f_var, xs), lmap(f_var, ys)),
            2,
            "Functoriality of map over append: map(f, xs ++ ys) = map(f, xs) ++ map(f, ys)",
        ),
        TheoremGoal(
            "len_append",
            list_len(append(xs, ys)),
            add(list_len(xs), list_len(ys)),
            2,
            "Length homomorphism: len(xs ++ ys) = len(xs) + len(ys)",
        ),
        # Tier 3: Famous Reverse Theorems!
        TheoremGoal(
            "rev_rev",
            rev(rev(xs)),
            xs,
            3,
            "Reverse involution (COLD — auto-conjectures rev(xs ++ [y]) = y :: rev(xs)!)",
        ),
        TheoremGoal(
            "rev_append",
            rev(append(xs, ys)),
            append(rev(ys), rev(xs)),
            3,
            "Reverse anti-homomorphism: rev(xs ++ ys) = rev(ys) ++ rev(xs)",
        ),
        TheoremGoal(
            "len_rev",
            list_len(rev(xs)),
            list_len(xs),
            4,
            "Reverse preserves length: len(rev(xs)) = len(xs)",
        ),
        TheoremGoal(
            "map_rev",
            lmap(f_var, rev(xs)),
            rev(lmap(f_var, xs)),
            4,
            "Naturality of rev: map(f, rev(xs)) = rev(map(f, xs))",
        ),
    )
    return Theory(
        name="FunctionalListAlgebra",
        axioms=axioms,
        constants=(nil, zero),
        unary_ops=("rev", "len", "S"),
        binary_ops=("cons", "append", "add", "map", "ap"),
        goals=goals,
        datatype_schemas=(LIST_SCHEMA, NAT_SCHEMA),
    )


def build_binary_tree_theory() -> Theory:
    """Labeled Binary Tree Algebra (`leaf`, `node(v, l, r)`): proves branching 2-IH structural
    induction theorems combining BinTree, List, and Nat!"""
    axioms = (
        ("mirror_leaf", mirror(leaf), leaf),
        ("mirror_node", mirror(node(x, l_var, r_var)), node(x, mirror(r_var), mirror(l_var))),
        ("size_leaf", tree_size(leaf), zero),
        ("size_node", tree_size(node(x, l_var, r_var)), succ(add(tree_size(l_var), tree_size(r_var)))),
        ("in_leaf", inorder(leaf), nil),
        ("in_node", inorder(node(x, l_var, r_var)), append(inorder(l_var), cons(x, inorder(r_var)))),
        ("add_zero", add(x, zero), x),
        ("add_succ", add(x, succ(y)), succ(add(x, y))),
        ("app_nil", append(nil, ys), ys),
        ("app_cons", append(cons(x, xs), ys), cons(x, append(xs, ys))),
        ("rev_nil", rev(nil), nil),
        ("rev_cons", rev(cons(x, xs)), append(rev(xs), cons(x, nil))),
    )
    goals = (
        # Tier 1: Foundational Tree, Nat, & List laws
        TheoremGoal("mirror_mirror", mirror(mirror(t_var)), t_var, 1, "2-IH Tree Involution: mirror(mirror(t)) = t"),
        TheoremGoal("zero_add", add(zero, x), x, 1, "0 + x = x"),
        TheoremGoal("succ_add", add(succ(x), y), succ(add(x, y)), 1, "S(x) + y = S(x + y)"),
        TheoremGoal("app_nil_r", append(xs, nil), xs, 1, "xs ++ nil = xs"),
        TheoremGoal("app_assoc", append(append(xs, ys), zs), append(xs, append(ys, zs)), 1, "(xs++ys)++zs = xs++(ys++zs)"),
        # Tier 2: Commutativity & Reverse anti-homomorphism
        TheoremGoal("add_comm", add(x, y), add(y, x), 2, "x + y = y + x"),
        TheoremGoal("rev_append", rev(append(xs, ys)), append(rev(ys), rev(xs)), 2, "rev(xs ++ ys) = rev(ys) ++ rev(xs)"),
        # Tier 3: Deep 2-IH Cross-Datatype Tree Theorems!
        TheoremGoal("size_mirror", tree_size(mirror(t_var)), tree_size(t_var), 3, "2-IH Tree Size Preservation: size(mirror(t)) = size(t)"),
        TheoremGoal(
            "inorder_mirror",
            inorder(mirror(t_var)),
            rev(inorder(t_var)),
            4,
            "2-IH Cross-Datatype Theorem: inorder(mirror(t)) = rev(inorder(t))",
        ),
    )
    return Theory(
        name="BinaryTreeAlgebra",
        axioms=axioms,
        constants=(leaf, nil, zero),
        unary_ops=("mirror", "size", "inorder", "rev", "S"),
        binary_ops=("add", "cons", "append"),
        goals=goals,
        datatype_schemas=(BINTREE_SCHEMA, LIST_SCHEMA, NAT_SCHEMA),
    )


def build_peano_exponentiation_theory() -> Theory:
    """Lean Natural Number Game — Power World: ONLY 6 bare Peano definitions (`add`, `mul`, `pow`)
    -> proves ALL addition, multiplication, AND exponentiation laws (`x^(y+z)`, `(x*y)^z`, `(x^y)^z`)!"""
    one_p = succ(zero)
    axioms = (
        ("add_zero", add(x, zero), x),
        ("add_succ", add(x, succ(y)), succ(add(x, y))),
        ("mul_zero", mul(x, zero), zero),
        ("mul_succ", mul(x, succ(y)), add(mul(x, y), x)),
        ("pow_zero", power(x, zero), one_p),
        ("pow_succ", power(x, succ(y)), mul(power(x, y), x)),
    )
    goals = (
        # Tier 1: Addition World
        TheoremGoal("zero_add", add(zero, x), x, 1, "0 + x = x"),
        TheoremGoal("succ_add", add(succ(x), y), succ(add(x, y)), 1, "S(x) + y = S(x + y)"),
        TheoremGoal("add_assoc", add(add(x, y), z), add(x, add(y, z)), 1, "(x + y) + z = x + (y + z)"),
        TheoremGoal("add_comm", add(x, y), add(y, x), 1, "x + y = y + x"),
        # Tier 2: Multiplication World
        TheoremGoal("zero_mul", mul(zero, x), zero, 2, "0 * x = 0"),
        TheoremGoal("mul_one", mul(x, one_p), x, 2, "x * 1 = x"),
        TheoremGoal("one_mul", mul(one_p, x), x, 2, "1 * x = x"),
        TheoremGoal("mul_distrib_l", mul(x, add(y, z)), add(mul(x, y), mul(x, z)), 2, "x*(y+z) = x*y + x*z"),
        TheoremGoal("succ_mul", mul(succ(x), y), add(mul(x, y), y), 2, "S(x)*y = x*y + y"),
        TheoremGoal("mul_comm", mul(x, y), mul(y, x), 2, "x * y = y * x"),
        TheoremGoal("mul_assoc", mul(mul(x, y), z), mul(x, mul(y, z)), 2, "(x * y) * z = x * (y * z)"),
        # Tier 3: Power World!
        TheoremGoal("pow_one", power(x, one_p), x, 3, "x ^ 1 = x"),
        TheoremGoal("one_pow", power(one_p, x), one_p, 3, "1 ^ x = 1"),
        TheoremGoal("pow_add", power(x, add(y, z)), mul(power(x, y), power(x, z)), 3, "x ^ (y + z) = (x ^ y) * (x ^ z)"),
        TheoremGoal("mul_pow", power(mul(x, y), z), mul(power(x, z), power(y, z)), 4, "(x * y) ^ z = (x ^ z) * (y ^ z)"),
        TheoremGoal("pow_mul", power(power(x, y), z), power(x, mul(y, z)), 4, "(x ^ y) ^ z = x ^ (y * z)"),
    )
    return Theory(
        name="PeanoPowerWorld",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("S",),
        binary_ops=("add", "mul", "pow"),
        goals=goals,
        datatype_schemas=(NAT_SCHEMA,),
    )


def build_huntington_1933_theory() -> Theory:
    """Huntington's Famous 1933 Minimal 3-Axiom Boolean Algebra (ZERO 0, ZERO 1, ZERO AND!).
    Axioms: `or_comm`, `or_assoc`, and Huntington's axiom `¬(¬x ∨ y) ∨ ¬(¬x ∨ ¬y) = x`."""
    axioms = (
        ("or_comm", b_or(x, y), b_or(y, x)),
        ("or_assoc", b_or(b_or(x, y), z), b_or(x, b_or(y, z))),
        ("huntington", b_or(b_not(b_or(b_not(x), y)), b_not(b_or(b_not(x), b_not(y)))), x),
    )
    goals = (
        TheoremGoal(
            "hunt_sym",
            b_or(b_not(b_or(y, b_not(x))), b_not(b_or(b_not(y), b_not(x)))),
            x,
            1,
            "Commuted Huntington form",
        ),
        TheoremGoal(
            "hunt_idemp_step",
            b_or(b_not(b_or(b_not(x), x)), b_not(b_or(b_not(x), b_not(x)))),
            x,
            1,
            "Huntington diagonal specialization (y = x)",
        ),
        TheoremGoal(
            "hunt_double_not_witness",
            b_or(b_not(b_or(b_not(b_not(x)), b_not(x))), b_not(b_or(b_not(b_not(x)), x))),
            b_not(x),
            2,
            "Huntington witness for ¬x",
        ),
        TheoremGoal(
            "hunt_or_idemp_core",
            b_not(b_or(b_not(b_or(b_not(x), x)), b_not(b_or(b_not(x), b_not(x))))),
            b_not(x),
            2,
            "Negated Huntington diagonal",
        ),
        TheoremGoal(
            "hunt_or_self_cancel",
            b_or(b_not(b_or(b_not(x), b_not(x))), b_not(b_or(b_not(x), x))),
            x,
            2,
            "Swapped Huntington diagonal",
        ),
    )
    return Theory(
        name="Huntington1933Minimal",
        axioms=axioms,
        constants=(),
        unary_ops=("not",),
        binary_ops=("or",),
        goals=goals,
    )


def build_commutative_ring_polynomials_theory() -> Theory:
    """Commutative Ring Polynomial Algebra from 7 bare axioms -> proves zero/sign rules,
    Binomial Square `(x+y)^2 = x^2 + 2xy + y^2`, and Difference of Squares `(x+y)(x-y) = x^2 - y^2`!"""
    axioms = (
        ("add_assoc", add(add(x, y), z), add(x, add(y, z))),
        ("add_comm", add(x, y), add(y, x)),
        ("add_id_r", add(x, zero), x),
        ("add_inv_r", add(x, neg(x)), zero),
        ("mul_assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("mul_comm", mul(x, y), mul(y, x)),
        ("distrib_l", mul(x, add(y, z)), add(mul(x, y), mul(x, z))),
    )
    goals = (
        TheoremGoal("add_id_l", add(zero, x), x, 1, "0 + x = x"),
        TheoremGoal("add_inv_l", add(neg(x), x), zero, 1, "-x + x = 0"),
        TheoremGoal("neg_zero", neg(zero), zero, 1, "-0 = 0"),
        TheoremGoal("double_neg", neg(neg(x)), x, 1, "--x = x"),
        TheoremGoal("distrib_r", mul(add(x, y), z), add(mul(x, z), mul(y, z)), 1, "(x+y)*z = x*z + y*z"),
        TheoremGoal("add_cancel_r", add(add(x, y), neg(y)), x, 2, "(x+y) + -y = x"),
        TheoremGoal("add_cancel_l", add(neg(x), add(x, y)), y, 2, "-x + (x+y) = y"),
        TheoremGoal("mul_zero_r", mul(x, zero), zero, 2, "x * 0 = 0"),
        TheoremGoal("mul_neg_r", mul(x, neg(y)), neg(mul(x, y)), 3, "x * -y = -(x*y)"),
        TheoremGoal("mul_neg_l", mul(neg(x), y), neg(mul(x, y)), 3, "-x * y = -(x*y)"),
        TheoremGoal("neg_mul_neg", mul(neg(x), neg(y)), mul(x, y), 3, "(-x)*(-y) = x*y"),
        TheoremGoal(
            "binomial_square",
            mul(add(x, y), add(x, y)),
            add(add(mul(x, x), add(mul(x, y), mul(x, y))), mul(y, y)),
            4,
            "Binomial square: (x + y)^2 = x^2 + (xy + xy) + y^2",
        ),
        TheoremGoal(
            "diff_of_squares",
            mul(add(x, y), add(x, neg(y))),
            add(mul(x, x), neg(mul(y, y))),
            4,
            "Difference of squares: (x + y)*(x - y) = x^2 - y^2",
        ),
    )
    return Theory(
        name="CommRingPolynomials",
        axioms=axioms,
        constants=(zero,),
        unary_ops=("neg",),
        binary_ops=("add", "mul"),
        goals=goals,
    )


def build_involutive_monoid_theory() -> Theory:
    """Involutive Monoid / Star-Algebra (Matrix Adjoint & Transpose Algebra) from 5 bare axioms.
    Notice `1† = 1` is NOT an axiom — it is proved from `id_l`, `id_r`, `dag_invol`, `dag_anti`!"""
    axioms = (
        ("assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("id_r", mul(x, one), x),
        ("id_l", mul(one, x), x),
        ("dag_invol", dag(dag(x)), x),
        ("dag_anti", dag(mul(x, y)), mul(dag(y), dag(x))),
    )
    goals = (
        TheoremGoal("dag_one", dag(one), one, 1, "Adjoint of identity: 1† = 1"),
        TheoremGoal("dag_triple", dag(mul(mul(x, y), z)), mul(dag(z), mul(dag(y), dag(x))), 1, "((x*y)*z)† = z†*(y†*x†)"),
        TheoremGoal("gram_hermitian", dag(mul(x, dag(x))), mul(x, dag(x)), 2, "Gram matrix (x*x†) is Hermitian"),
        TheoremGoal("gram_hermitian_l", dag(mul(dag(x), x)), mul(dag(x), x), 2, "(x†*x) is Hermitian"),
        TheoremGoal(
            "congruence_hermitian",
            dag(mul(mul(x, mul(y, dag(y))), dag(x))),
            mul(mul(x, mul(y, dag(y))), dag(x)),
            3,
            "Congruence preserves Hermitian Gram form: (x*(y*y†)*x†)† = x*(y*y†)*x†",
        ),
        TheoremGoal(
            "quad_dag",
            dag(mul(mul(x, y), mul(z, w))),
            mul(mul(dag(w), dag(z)), mul(dag(y), dag(x))),
            3,
            "4-factor adjoint anti-homomorphism",
        ),
    )
    return Theory(
        name="InvolutiveMonoidStarAlg",
        axioms=axioms,
        constants=(one,),
        unary_ops=("dag",),
        binary_ops=("mul",),
        goals=goals,
    )


def build_category_monad_theory() -> Theory:
    """Category Theory, Functors, & Mac Lane Monads -> proves Kleisli Identity & Associativity!"""
    axioms = (
        ("comp_assoc", comp(comp(x, y), z), comp(x, comp(y, z))),
        ("comp_id_l", comp(id_c, x), x),
        ("comp_id_r", comp(x, id_c), x),
        ("fmap_id", fmap(id_c), id_c),
        ("fmap_comp", fmap(comp(x, y)), comp(fmap(x), fmap(y))),
        ("monad_unit_l", comp(join_c, unit_c), id_c),
        ("monad_unit_r", comp(join_c, fmap(unit_c)), id_c),
        ("monad_assoc", comp(join_c, join_c), comp(join_c, fmap(join_c))),
        ("nat_unit", comp(fmap(x), unit_c), comp(unit_c, x)),
        ("nat_join", comp(fmap(x), join_c), comp(join_c, fmap(fmap(x)))),
    )
    # Kleisli composition of g and f:  kcomp(g, f) = join ∘ fmap(g) ∘ f
    def kcomp(g: Term, f: Term) -> Term:
        return comp(comp(join_c, fmap(g)), f)

    goals = (
        TheoremGoal("fmap_triple", fmap(comp(comp(f_var, g_var), h_var)), comp(fmap(f_var), comp(fmap(g_var), fmap(h_var))), 1, "Triple functor composition"),
        TheoremGoal("kleisli_id_r", kcomp(f_var, unit_c), f_var, 1, "Kleisli right unit: (join ∘ fmap(f)) ∘ unit = f"),
        TheoremGoal("kleisli_id_l", kcomp(unit_c, f_var), f_var, 1, "Kleisli left unit: (join ∘ fmap(unit)) ∘ f = f"),
        TheoremGoal("join_fmap_join_nat", comp(comp(join_c, fmap(join_c)), fmap(fmap(f_var))), comp(comp(join_c, fmap(f_var)), join_c), 2, "Naturality square of monad join"),
        TheoremGoal("kleisli_assoc", kcomp(h_var, kcomp(g_var, f_var)), kcomp(kcomp(h_var, g_var), f_var), 3, "Kleisli composition associativity: h >=> (g >=> f) = (h >=> g) >=> f"),
    )
    return Theory(
        name="CategoryMonadLaws",
        axioms=axioms,
        constants=(id_c, unit_c, join_c),
        unary_ops=("fmap",),
        binary_ops=("comp",),
        goals=goals,
    )


def build_kleene_semiring_theory() -> Theory:
    """Idempotent Semiring + Kleene Star Algebra (Regular Expression Algebra!)."""
    axioms = (
        ("add_assoc", add(add(x, y), z), add(x, add(y, z))),
        ("add_comm", add(x, y), add(y, x)),
        ("add_zero", add(x, zero), x),
        ("add_idemp", add(x, x), x),
        ("mul_assoc", mul(mul(x, y), z), mul(x, mul(y, z))),
        ("mul_one_r", mul(x, one), x),
        ("mul_one_l", mul(one, x), x),
        ("mul_zero_r", mul(x, zero), zero),
        ("mul_zero_l", mul(zero, x), zero),
        ("distrib_l", mul(x, add(y, z)), add(mul(x, y), mul(x, z))),
        ("distrib_r", mul(add(x, y), z), add(mul(x, z), mul(y, z))),
        ("star_unfold_l", add(one, mul(x, star(x))), star(x)),
        ("star_unfold_r", add(one, mul(star(x), x)), star(x)),
        ("star_mul", mul(star(x), star(x)), star(x)),
        ("star_star", star(star(x)), star(x)),
    )
    goals = (
        TheoremGoal("zero_star", star(zero), one, 1, "0* = 1 (empty language Kleene star)"),
        TheoremGoal("one_star", star(one), one, 1, "1* = 1"),
        TheoremGoal("star_plus_one", add(one, star(x)), star(x), 1, "1 + x* = x*"),
        TheoremGoal("star_plus_xx", add(mul(x, star(x)), star(x)), star(x), 2, "x* absorbs x·x*"),
        TheoremGoal("star_absorb_x", add(x, star(x)), star(x), 2, "x + x* = x*"),
        TheoremGoal("one_plus_x_star", mul(add(one, x), star(x)), star(x), 3, "(1 + x) · x* = x*"),
        TheoremGoal("star_one_plus_x", mul(star(x), add(one, x)), star(x), 3, "x* · (1 + x) = x*"),
        TheoremGoal(
            "regex_square_expand",
            mul(add(one, x), add(one, x)),
            add(one, add(x, mul(x, x))),
            3,
            "(1 + x)^2 = 1 + x + x^2 in idempotent semiring",
        ),
    )
    return Theory(
        name="KleeneRegexAlgebra",
        axioms=axioms,
        constants=(zero, one),
        unary_ops=("star",),
        binary_ops=("add", "mul"),
        goals=goals,
    )


def build_quasigroup_loop_theory() -> Theory:
    """Non-Associative Quasigroup & Loop Division Algebra (Latin Square axioms!)."""
    axioms = (
        ("ldiv_cancel", ldiv(x, mul(x, y)), y),
        ("ldiv_mul", mul(x, ldiv(x, y)), y),
        ("rdiv_cancel", rdiv(mul(x, y), y), x),
        ("rdiv_mul", mul(rdiv(x, y), y), x),
        ("id_r", mul(x, e), x),
        ("id_l", mul(e, x), x),
    )
    goals = (
        TheoremGoal("e_ldiv", ldiv(e, x), x, 1, "e \\ x = x"),
        TheoremGoal("rdiv_e", rdiv(x, e), x, 1, "x / e = x"),
        TheoremGoal("self_ldiv", ldiv(x, x), e, 1, "x \\ x = e"),
        TheoremGoal("self_rdiv", rdiv(x, x), e, 1, "x / x = e"),
        TheoremGoal("rdiv_ldiv_id", rdiv(x, ldiv(x, x)), x, 2, "x / (x \\ x) = x"),
        TheoremGoal("nested_loop_cancel", ldiv(x, mul(x, rdiv(mul(y, z), z))), y, 2, "x \\ (x * ((y * z) / z)) = y"),
        TheoremGoal("loop_inv_prod", mul(x, ldiv(x, rdiv(e, e))), e, 2, "x * (x \\ (e / e)) = e"),
    )
    return Theory(
        name="QuasigroupLoopAlgebra",
        axioms=axioms,
        constants=(e,),
        unary_ops=(),
        binary_ops=("mul", "ldiv", "rdiv"),
        goals=goals,
    )


def build_mega_unified_theory() -> Theory:
    """36-Axiom Unified Multi-Domain Mega-Brain Stress Test!

    Loads 6 COMPLETELY DIFFERENT mathematical domains simultaneously into ONE single brain
    (using clean domain-scoped symbols so axioms are 100% consistent):
      1. Group Theory         (3 bare right-axioms: gmul, ginv, ge)
      2. Boolean Algebra      (10 bare axioms: or, and, not, 0, 1)
      3. Involutive Monoids   (5 bare axioms: smul, dag, s1)
      4. Category & Monads    (10 bare axioms: comp, fmap, id, unit, join)
      5. SKI Combinators      (2 bare axioms: ap, S, K)
      6. Quasigroups & Loops  (6 bare axioms: lmul, ldiv, rdiv, le)
    Total: 36 SIMULTANEOUS BASE AXIOMS -> proves flagship deep theorems from ALL 6 domains
    inside ONE single brain with ZERO catastrophic interference via symbol-indexed selection!
    """
    ge = Const("ge")
    s1 = Const("s1")
    le = Const("le")
    gmul = lambda a, b: App("gmul", (a, b))
    ginv = lambda a: App("ginv", (a,))
    smul = lambda a, b: App("smul", (a, b))
    lmul = lambda a, b: App("lmul", (a, b))

    axioms = (
        # Domain 1: Group Theory (3 axioms)
        ("g_assoc", gmul(gmul(x, y), z), gmul(x, gmul(y, z))),
        ("g_id_r", gmul(x, ge), x),
        ("g_inv_r", gmul(x, ginv(x)), ge),
        # Domain 2: Boolean Algebra (10 axioms)
        ("b_or_comm", b_or(x, y), b_or(y, x)),
        ("b_and_comm", b_and(x, y), b_and(y, x)),
        ("b_or_assoc", b_or(b_or(x, y), z), b_or(x, b_or(y, z))),
        ("b_and_assoc", b_and(b_and(x, y), z), b_and(x, b_and(y, z))),
        ("b_distrib_or", b_or(x, b_and(y, z)), b_and(b_or(x, y), b_or(x, z))),
        ("b_distrib_and", b_and(x, b_or(y, z)), b_or(b_and(x, y), b_and(x, z))),
        ("b_or_id", b_or(x, zero), x),
        ("b_and_id", b_and(x, one), x),
        ("b_or_comp", b_or(x, b_not(x)), one),
        ("b_and_comp", b_and(x, b_not(x)), zero),
        # Domain 3: Involutive Monoid (5 axioms)
        ("s_assoc", smul(smul(x, y), z), smul(x, smul(y, z))),
        ("s_id_r", smul(x, s1), x),
        ("s_id_l", smul(s1, x), x),
        ("s_dag_invol", dag(dag(x)), x),
        ("s_dag_anti", dag(smul(x, y)), smul(dag(y), dag(x))),
        # Domain 4: Category Theory & Monads (10 axioms)
        ("c_assoc", comp(comp(x, y), z), comp(x, comp(y, z))),
        ("c_id_l", comp(id_c, x), x),
        ("c_id_r", comp(x, id_c), x),
        ("c_fmap_id", fmap(id_c), id_c),
        ("c_fmap_comp", fmap(comp(x, y)), comp(fmap(x), fmap(y))),
        ("c_unit_l", comp(join_c, unit_c), id_c),
        ("c_unit_r", comp(join_c, fmap(unit_c)), id_c),
        ("c_monad_assoc", comp(join_c, join_c), comp(join_c, fmap(join_c))),
        ("c_nat_unit", comp(fmap(x), unit_c), comp(unit_c, x)),
        ("c_nat_join", comp(fmap(x), join_c), comp(join_c, fmap(fmap(x)))),
        # Domain 5: SKI Combinatory Logic (2 axioms)
        ("ski_K", ap(K_comb, x, y), x),
        ("ski_S", ap(S_comb, x, y, z), ap(ap(x, z), ap(y, z))),
        # Domain 6: Quasigroups & Loops (6 axioms)
        ("q_ldiv_c", ldiv(x, lmul(x, y)), y),
        ("q_ldiv_m", lmul(x, ldiv(x, y)), y),
        ("q_rdiv_c", rdiv(lmul(x, y), y), x),
        ("q_rdiv_m", lmul(rdiv(x, y), y), x),
        ("q_id_r", lmul(x, le), x),
        ("q_id_l", lmul(le, x), x),
    )

    B_term = ap(S_comb, ap(K_comb, S_comb), K_comb)
    C_term = ap(S_comb, ap(S_comb, ap(K_comb, B_term), S_comb), ap(K_comb, K_comb))
    kcomp = lambda g, f: comp(comp(join_c, fmap(g)), f)

    goals = (
        # Interleaved multi-domain continual ladder (stress-tests zero catastrophic forgetting!)
        TheoremGoal("mega_g_left_inv", gmul(ginv(x), x), ge, 1, "[Group] Left inverse"),
        TheoremGoal("mega_b_or_idemp", b_or(x, x), x, 1, "[Bool] OR idempotence"),
        TheoremGoal("mega_s_dag_one", dag(s1), s1, 1, "[StarAlg] 1† = 1"),
        TheoremGoal("mega_c_kleisli_r", kcomp(f_var, unit_c), f_var, 1, "[Monad] Kleisli right unit"),
        TheoremGoal("mega_ski_B", ap(B_term, f_var, g_var, x), ap(f_var, ap(g_var, x)), 1, "[SKI] Bluebird B"),
        TheoremGoal("mega_q_self_ldiv", ldiv(x, x), le, 1, "[Loop] x \\ x = e"),
        TheoremGoal("mega_g_left_id", gmul(ge, x), x, 2, "[Group] Left identity"),
        TheoremGoal("mega_b_or_dom", b_or(x, one), one, 2, "[Bool] OR domination"),
        TheoremGoal("mega_b_absorb_or", b_or(x, b_and(x, y)), x, 2, "[Bool] OR absorption"),
        TheoremGoal("mega_s_gram", dag(smul(x, dag(x))), smul(x, dag(x)), 2, "[StarAlg] Gram Hermitian"),
        TheoremGoal("mega_c_kleisli_l", kcomp(unit_c, f_var), f_var, 2, "[Monad] Kleisli left unit"),
        TheoremGoal("mega_q_nested", ldiv(x, lmul(x, rdiv(lmul(y, z), z))), y, 2, "[Loop] Nested cancel"),
        TheoremGoal("mega_g_double_inv", ginv(ginv(x)), x, 3, "[Group] Double inverse"),
        TheoremGoal("mega_g_inv_swap", gmul(gmul(x, y), gmul(ginv(y), ginv(x))), ge, 3, "[Group] Swap cancel"),
        TheoremGoal("mega_g_socks", ginv(gmul(x, y)), gmul(ginv(y), ginv(x)), 3, "[Group] Socks-and-Shoes"),
        TheoremGoal("mega_b_shannon", b_or(b_and(x, y), b_and(b_not(x), y)), y, 3, "[Bool] Shannon split"),
        TheoremGoal("mega_c_kleisli_assoc", kcomp(h_var, kcomp(g_var, f_var)), kcomp(kcomp(h_var, g_var), f_var), 3, "[Monad] Kleisli assoc"),
        TheoremGoal("mega_ski_C_flip", ap(C_term, f_var, x, y), ap(f_var, y, x), 3, "[SKI] Cardinal flip C"),
        TheoremGoal("mega_g_commutator", ginv(gmul(gmul(x, y), gmul(ginv(x), ginv(y)))), gmul(gmul(y, x), gmul(ginv(y), ginv(x))), 4, "[Group] Commutator inverse"),
        TheoremGoal("mega_s_cong_herm", dag(smul(smul(x, smul(y, dag(y))), dag(x))), smul(smul(x, smul(y, dag(y))), dag(x)), 4, "[StarAlg] Congruence Hermitian"),
    )

    return Theory(
        name="MegaUnified36Axioms",
        axioms=axioms,
        constants=(ge, zero, one, s1, id_c, unit_c, join_c, S_comb, K_comb, le),
        unary_ops=("ginv", "not", "dag", "fmap"),
        binary_ops=("gmul", "or", "and", "smul", "comp", "ap", "lmul", "ldiv", "rdiv"),
        goals=goals,
    )
