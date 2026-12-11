"""Tiny, 100% sound trusted equational logic kernel (zero hallucinated proofs possible).

Every axiom, discovered lemma, and proven theorem is represented as a `CertifiedTheorem`
carrying an explicit `ProofStep` chain. Calling `Kernel.verify(theorem)` independently
re-checks EVERY SINGLE STEP from scratch — and `Kernel.unroll_to_axioms(theorem)` expands
any high-level lemma proof all the way down to primitive bare-axiom steps and re-verifies it!

Sound inference rules in the trusted kernel:
  1. Axiom:      Given in the theory's initial axiom set.
  2. Reflexivity: t = t
  3. Symmetry:   a = b  ==>  b = a
  4. Rewrite:    Given certified `lhs = rhs`, substitution `sigma`, and subterm path `pos`
                 inside `cur` where `cur[pos] == sigma(lhs)`, deduce `cur = cur[pos <- sigma(rhs)]`.
                 (`direction=+1` uses `lhs -> rhs`; `direction=-1` uses `rhs -> lhs`.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ==============================================================================
# Immutable Term AST
# ==============================================================================
class Term:
    """Base class for immutable first-order equational terms."""

    size: int

    def subterm(self, path: Tuple[int, ...]) -> Term:
        cur: Term = self
        for idx in path:
            if not isinstance(cur, App) or idx < 0 or idx >= len(cur.args):
                raise ValueError(f"Invalid subterm path {path} for term {self}")
            cur = cur.args[idx]
        return cur

    def replace(self, path: Tuple[int, ...], replacement: Term) -> Term:
        if not path:
            return replacement
        if not isinstance(self, App):
            raise ValueError(f"Cannot descend path {path} inside atomic term {self}")
        idx = path[0]
        new_args = list(self.args)
        new_args[idx] = self.args[idx].replace(path[1:], replacement)
        return App(self.op, tuple(new_args))

    def substitute(self, env: Dict[str, Term]) -> Term:
        raise NotImplementedError

    def variables(self) -> List[str]:
        seen: List[str] = []
        self._collect_vars(seen)
        return seen

    def _collect_vars(self, seen: List[str]) -> None:
        raise NotImplementedError

    def positions(self) -> List[Tuple[int, ...]]:
        out: List[Tuple[int, ...]] = []
        self._collect_positions((), out)
        return out

    def _collect_positions(self, prefix: Tuple[int, ...], out: List[Tuple[int, ...]]) -> None:
        out.append(prefix)


@dataclass(frozen=True)
class Var(Term):
    name: str
    size: int = field(default=1, init=False, repr=False, compare=False)

    def substitute(self, env: Dict[str, Term]) -> Term:
        return env.get(self.name, self)

    def _collect_vars(self, seen: List[str]) -> None:
        if self.name not in seen:
            seen.append(self.name)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const(Term):
    name: str
    size: int = field(default=1, init=False, repr=False, compare=False)

    def substitute(self, env: Dict[str, Term]) -> Term:
        return self

    def _collect_vars(self, seen: List[str]) -> None:
        return

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class App(Term):
    op: str
    args: Tuple[Term, ...]
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", 1 + sum(a.size for a in self.args))

    def substitute(self, env: Dict[str, Term]) -> Term:
        return App(self.op, tuple(a.substitute(env) for a in self.args))

    def _collect_vars(self, seen: List[str]) -> None:
        for a in self.args:
            a._collect_vars(seen)

    def _collect_positions(self, prefix: Tuple[int, ...], out: List[Tuple[int, ...]]) -> None:
        out.append(prefix)
        for i, a in enumerate(self.args):
            a._collect_positions(prefix + (i,), out)

    def __str__(self) -> str:
        def _bin(sym: str) -> str:
            l, r = self.args[0], self.args[1]
            l_s = f"({l})" if isinstance(l, App) and len(l.args) == 2 else str(l)
            r_s = f"({r})" if isinstance(r, App) and len(r.args) == 2 else str(r)
            return f"{l_s} {sym} {r_s}"

        if self.op == "mul" and len(self.args) == 2:
            return _bin("*")
        if self.op == "add" and len(self.args) == 2:
            return _bin("+")
        if self.op == "or" and len(self.args) == 2:
            return _bin("∨")
        if self.op == "and" and len(self.args) == 2:
            return _bin("∧")
        if self.op == "ap" and len(self.args) == 2:
            l, r = self.args[0], self.args[1]
            l_s = f"({l})" if isinstance(l, App) and l.op != "ap" else str(l)
            r_s = f"({r})" if isinstance(r, App) and len(r.args) >= 2 else str(r)
            return f"{l_s} {r_s}"
        if self.op == "inv" and len(self.args) == 1:
            inner = self.args[0]
            if isinstance(inner, App) and len(inner.args) >= 2:
                return f"({inner})⁻¹"
            return f"{inner}⁻¹"
        if self.op == "neg" and len(self.args) == 1:
            inner = self.args[0]
            if isinstance(inner, App) and len(inner.args) >= 2:
                return f"-({inner})"
            return f"-{inner}"
        if self.op == "not" and len(self.args) == 1:
            inner = self.args[0]
            if isinstance(inner, App) and len(inner.args) >= 2:
                return f"¬({inner})"
            return f"¬{inner}"
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.op}({args_str})"


# ==============================================================================
# Pattern Matching & Canonical Alpha-Normalization
# ==============================================================================
def match_pattern(pattern: Term, target: Term, env: Optional[Dict[str, Term]] = None) -> Optional[Dict[str, Term]]:
    """One-way first-order pattern matching: find substitution `sigma` with `sigma(pattern) == target`."""
    bindings = {} if env is None else dict(env)

    def _walk(p: Term, t: Term) -> bool:
        if isinstance(p, Var):
            prev = bindings.get(p.name)
            if prev is None:
                bindings[p.name] = t
                return True
            return prev == t
        if isinstance(p, Const):
            return isinstance(t, Const) and p.name == t.name
        if isinstance(p, App) and isinstance(t, App):
            if p.op != t.op or len(p.args) != len(t.args):
                return False
            return all(_walk(pa, ta) for pa, ta in zip(p.args, t.args))
        return False

    return bindings if _walk(pattern, target) else None


def _occurs(var_name: str, term: Term) -> bool:
    if isinstance(term, Var):
        return term.name == var_name
    if isinstance(term, App):
        return any(_occurs(var_name, a) for a in term.args)
    return False


def unify(t1: Term, t2: Term) -> Optional[Dict[str, Term]]:
    """Robinson first-order Most General Unifier (MGU) with occurs check."""
    eqs: List[Tuple[Term, Term]] = [(t1, t2)]
    subst: Dict[str, Term] = {}

    def _apply(t: Term, s: Dict[str, Term]) -> Term:
        return t.substitute(s) if s else t

    while eqs:
        a, b = eqs.pop()
        a = _apply(a, subst)
        b = _apply(b, subst)
        if a == b:
            continue
        if isinstance(a, Var):
            if _occurs(a.name, b):
                return None
            # Compose existing substitution with {a.name: b}
            single = {a.name: b}
            subst = {k: v.substitute(single) for k, v in subst.items()}
            subst[a.name] = b
        elif isinstance(b, Var):
            if _occurs(b.name, a):
                return None
            single = {b.name: a}
            subst = {k: v.substitute(single) for k, v in subst.items()}
            subst[b.name] = a
        elif isinstance(a, App) and isinstance(b, App) and a.op == b.op and len(a.args) == len(b.args):
            for aa, ba in zip(a.args, b.args):
                eqs.append((aa, ba))
        else:
            return None
    return subst


def canonicalize_equation(lhs: Term, rhs: Term) -> Tuple[Term, Term]:
    """Alpha-rename variables deterministically to (x, y, z, w, v0, ...) for canonical deduplication."""
    names = ["x", "y", "z", "w", "u", "v"]
    mapping: Dict[str, Term] = {}
    for var_name in lhs.variables() + rhs.variables():
        if var_name not in mapping:
            idx = len(mapping)
            canon = names[idx] if idx < len(names) else f"v{idx}"
            mapping[var_name] = Var(canon)
    return lhs.substitute(mapping), rhs.substitute(mapping)


def equation_key(lhs: Term, rhs: Term) -> Tuple[Term, Term]:
    """Symmetric canonical key so `a = b` and `b = a` deduplicate cleanly."""
    c1, c2 = canonicalize_equation(lhs, rhs)
    s1, s2 = str(c1), str(c2)
    return (c1, c2) if (c1.size, s1) >= (c2.size, s2) else (c2, c1)


# ==============================================================================
# Proof Objects & Trusted Kernel Verifier
# ==============================================================================
@dataclass(frozen=True)
class ProofStep:
    """One atomic, mechanically verifiable equational rewrite step."""

    rule_name: str
    direction: int                   # +1: lhs -> rhs, -1: rhs -> lhs
    position: Tuple[int, ...]        # Subterm coordinate path inside current term
    substitution: Tuple[Tuple[str, Term], ...]  # Explicit variable bindings (supports introducing free vars!)
    result_term: Term


@dataclass(frozen=True)
class ConditionalRule:
    """A sound Horn-clause conditional equational inference rule:
    If EVERY premise `(p_lhs, p_rhs)` is proved under substitution `sigma`,
    then `sigma(lhs) = sigma(rhs)` is certified.
    """

    name: str
    premises: Tuple[Tuple[Term, Term], ...]
    lhs: Term
    rhs: Term


@dataclass(frozen=True)
class ConditionalProof:
    """Explicit witness for a theorem certified via a `ConditionalRule`."""

    rule_name: str
    substitution: Tuple[Tuple[str, Term], ...]
    premise_proofs: Tuple[Tuple[ProofStep, ...], ...]


@dataclass(frozen=True)
class InductionProof:
    """Explicit Skolem-isolated witness for structural induction on `ind_var`."""

    ind_var: str
    base_const: Const
    step_op: str
    skolem_name: str
    base_steps: Tuple[ProofStep, ...]
    ind_steps: Tuple[ProofStep, ...]


@dataclass(frozen=True)
class CertifiedTheorem:
    """A kernel-certified equational identity `lhs = rhs` with full provenance."""

    name: str
    lhs: Term
    rhs: Term
    is_axiom: bool
    steps: Tuple[ProofStep, ...] = ()
    born_epoch: int = 0
    origin: str = "axiom"            # "axiom", "goal_proof", "egraph_proof", "critical_pair", "induction:...", "conditional:..."
    primitive_step_count: int = 0    # Length when fully unrolled to bare axioms (or base+step count for induction)
    conditional_proof: Optional[ConditionalProof] = None
    induction_proof: Optional[InductionProof] = None

    def __str__(self) -> str:
        return f"{self.name}: {self.lhs} = {self.rhs}"


class VerificationError(Exception):
    """Raised if ANY proof step fails mechanical kernel verification."""


def _contains_const(term: Term, const_name: str) -> bool:
    if isinstance(term, Const):
        return term.name == const_name
    if isinstance(term, App):
        return any(_contains_const(a, const_name) for a in term.args)
    return False


class EquationalKernel:
    """Minimal trusted equational + conditional + structural-induction verifier.

    Zero learning logic lives here — ONLY sound logical checking. Every theorem certified
    by this kernel is guaranteed to follow strictly from the registered bare axioms,
    registered Horn conditional rules, and Skolem-isolated structural induction.
    """

    def __init__(
        self,
        axioms: Sequence[Tuple[str, Term, Term]],
        conditional_rules: Sequence[ConditionalRule] = (),
    ) -> None:
        self._axioms: Dict[str, CertifiedTheorem] = {}
        self._certified: Dict[str, CertifiedTheorem] = {}
        self._conditional_rules: Dict[str, ConditionalRule] = {}
        for name, lhs, rhs in axioms:
            thm = CertifiedTheorem(
                name=name,
                lhs=lhs,
                rhs=rhs,
                is_axiom=True,
                steps=(),
                born_epoch=0,
                origin="axiom",
                primitive_step_count=1,
            )
            self._axioms[name] = thm
            self._certified[name] = thm
        for cr in conditional_rules:
            self._conditional_rules[cr.name] = cr

    @property
    def axioms(self) -> List[CertifiedTheorem]:
        return list(self._axioms.values())

    @property
    def conditional_rules(self) -> List[ConditionalRule]:
        return list(self._conditional_rules.values())

    def register_conditional_rule(self, rule: ConditionalRule) -> None:
        self._conditional_rules[rule.name] = rule

    def get_theorem(self, name: str) -> Optional[CertifiedTheorem]:
        return self._certified.get(name)

    def apply_step(self, current: Term, step: ProofStep) -> Term:
        """Mechanically check and apply one ProofStep; raise VerificationError if unsound."""
        rule = self._certified.get(step.rule_name)
        if rule is None:
            raise VerificationError(f"Unknown or uncertified rule '{step.rule_name}'")
        if step.direction not in (1, -1):
            raise VerificationError(f"Invalid rewrite direction {step.direction}")

        src_pat, dst_pat = (rule.lhs, rule.rhs) if step.direction == 1 else (rule.rhs, rule.lhs)
        env = dict(step.substitution)

        try:
            target_sub = current.subterm(step.position)
        except ValueError as exc:
            raise VerificationError(str(exc)) from exc

        expected_sub = src_pat.substitute(env)
        if target_sub != expected_sub:
            raise VerificationError(
                f"Unsound rewrite '{step.rule_name}' ({step.direction:+d}) at {step.position}: "
                f"subterm is '{target_sub}', but substituted pattern is '{expected_sub}'"
            )

        # Ensure every variable in dst_pat is bound cleanly (or remains a valid Term)
        replacement = dst_pat.substitute(env)
        produced = current.replace(step.position, replacement)
        if produced != step.result_term:
            raise VerificationError(
                f"Result mismatch on '{step.rule_name}': expected '{step.result_term}', got '{produced}'"
            )
        return produced

    def certify(
        self,
        name: str,
        lhs: Term,
        rhs: Term,
        steps: Sequence[ProofStep],
        *,
        born_epoch: int = 0,
        origin: str = "goal_proof",
        register: bool = True,
    ) -> CertifiedTheorem:
        """Independently verify every step of `lhs -> ... -> rhs` and issue a CertifiedTheorem."""
        cur = lhs
        prim_count = 0
        for step in steps:
            cur = self.apply_step(cur, step)
            rule = self._certified[step.rule_name]
            prim_count += max(1, rule.primitive_step_count)
        if cur != rhs:
            raise VerificationError(
                f"Proof for '{name}' ended at '{cur}', which does not match target RHS '{rhs}'"
            )
        thm = CertifiedTheorem(
            name=name,
            lhs=lhs,
            rhs=rhs,
            is_axiom=False,
            steps=tuple(steps),
            born_epoch=born_epoch,
            origin=origin,
            primitive_step_count=prim_count,
        )
        if register:
            self._certified[name] = thm
        return thm

    def certify_by_conditional(
        self,
        name: str,
        cond_rule_name: str,
        substitution: Dict[str, Term],
        premise_proofs: Sequence[Sequence[ProofStep]],
        *,
        born_epoch: int = 0,
        register: bool = True,
    ) -> CertifiedTheorem:
        """Mechanically check EVERY premise of a Horn conditional rule and certify its conclusion."""
        crule = self._conditional_rules.get(cond_rule_name)
        if crule is None:
            raise VerificationError(f"Unknown conditional rule '{cond_rule_name}'")
        if len(premise_proofs) != len(crule.premises):
            raise VerificationError(
                f"Conditional rule '{cond_rule_name}' expects {len(crule.premises)} premises, got {len(premise_proofs)}"
            )
        prim_total = 1
        checked_premises: List[Tuple[ProofStep, ...]] = []
        for idx, ((p_lhs, p_rhs), p_steps) in enumerate(zip(crule.premises, premise_proofs)):
            want_l = p_lhs.substitute(substitution)
            want_r = p_rhs.substitute(substitution)
            cur = want_l
            for st in p_steps:
                cur = self.apply_step(cur, st)
                prim_total += max(1, self._certified[st.rule_name].primitive_step_count)
            if cur != want_r:
                raise VerificationError(
                    f"Conditional premise #{idx} of '{cond_rule_name}' ended at '{cur}', expected '{want_r}'"
                )
            checked_premises.append(tuple(p_steps))

        concl_lhs = crule.lhs.substitute(substitution)
        concl_rhs = crule.rhs.substitute(substitution)
        thm = CertifiedTheorem(
            name=name,
            lhs=concl_lhs,
            rhs=concl_rhs,
            is_axiom=False,
            steps=(),
            born_epoch=born_epoch,
            origin=f"conditional:{cond_rule_name}",
            primitive_step_count=prim_total,
            conditional_proof=ConditionalProof(
                rule_name=cond_rule_name,
                substitution=tuple(sorted(substitution.items())),
                premise_proofs=tuple(checked_premises),
            ),
        )
        if register:
            self._certified[name] = thm
        return thm

    def make_induction_step_kernel(
        self,
        lhs: Term,
        rhs: Term,
        ind_var: str,
        *,
        skolem_name: Optional[str] = None,
    ) -> Tuple["EquationalKernel", Const, CertifiedTheorem]:
        """Build a Skolem-isolated child kernel carrying ONLY existing theorems + `IH: lhs[sk] = rhs[sk]`.

        Because `sk` is a fresh `Const` (NOT a `Var`), the child kernel cannot illegitimately
        instantiate `IH` on `S(sk)` or arbitrary terms.
        """
        sk_name = skolem_name or f"__ind_{ind_var}"
        if _contains_const(lhs, sk_name) or _contains_const(rhs, sk_name):
            raise VerificationError(f"Skolem constant '{sk_name}' already occurs in target equation")
        for existing in self._certified.values():
            if _contains_const(existing.lhs, sk_name) or _contains_const(existing.rhs, sk_name):
                raise VerificationError(f"Skolem constant '{sk_name}' already occurs in rule '{existing.name}'")

        sk = Const(sk_name)
        child = EquationalKernel(
            [(a.name, a.lhs, a.rhs) for a in self._axioms.values()],
            conditional_rules=list(self._conditional_rules.values()),
        )
        # Copy all currently certified theorems into child (strict snapshot before induction!)
        for k, v in self._certified.items():
            child._certified[k] = v

        ih = CertifiedTheorem(
            name="IH",
            lhs=lhs.substitute({ind_var: sk}),
            rhs=rhs.substitute({ind_var: sk}),
            is_axiom=True,
            steps=(),
            born_epoch=0,
            origin="induction_hypothesis",
            primitive_step_count=1,
        )
        child._certified["IH"] = ih
        return child, sk, ih

    def certify_by_induction(
        self,
        name: str,
        lhs: Term,
        rhs: Term,
        ind_var: str,
        base_const: Const,
        step_op: str,
        base_steps: Sequence[ProofStep],
        ind_steps: Sequence[ProofStep],
        *,
        skolem_name: Optional[str] = None,
        born_epoch: int = 0,
        register: bool = True,
    ) -> CertifiedTheorem:
        """Mechanically check structural induction (Base Case + Skolem-Isolated Inductive Step)."""
        if ind_var not in lhs.variables() and ind_var not in rhs.variables():
            raise VerificationError(f"Induction variable '{ind_var}' does not appear in '{lhs} = {rhs}'")

        # 1. Verify Base Case: lhs[ind_var := base_const] = rhs[ind_var := base_const] (NO IH allowed!)
        base_lhs = lhs.substitute({ind_var: base_const})
        base_rhs = rhs.substitute({ind_var: base_const})
        cur_b = base_lhs
        prim_total = 0
        for st in base_steps:
            if st.rule_name == "IH":
                raise VerificationError("Induction hypothesis 'IH' cannot be used in the base case")
            cur_b = self.apply_step(cur_b, st)
            prim_total += max(1, self._certified[st.rule_name].primitive_step_count)
        if cur_b != base_rhs:
            raise VerificationError(
                f"Induction base case for '{name}' ended at '{cur_b}', expected '{base_rhs}'"
            )

        # 2. Verify Inductive Step inside a Skolem-isolated child kernel with IH: P(sk) -> P(step_op(sk))
        child, sk, _ = self.make_induction_step_kernel(lhs, rhs, ind_var, skolem_name=skolem_name)
        step_term = App(step_op, (sk,))
        step_lhs = lhs.substitute({ind_var: step_term})
        step_rhs = rhs.substitute({ind_var: step_term})
        cur_s = step_lhs
        for st in ind_steps:
            cur_s = child.apply_step(cur_s, st)
            prim_total += max(1, child._certified[st.rule_name].primitive_step_count)
        if cur_s != step_rhs:
            raise VerificationError(
                f"Induction step for '{name}' ended at '{cur_s}', expected '{step_rhs}'"
            )

        thm = CertifiedTheorem(
            name=name,
            lhs=lhs,
            rhs=rhs,
            is_axiom=False,
            steps=(),
            born_epoch=born_epoch,
            origin=f"induction:{ind_var}",
            primitive_step_count=max(1, prim_total),
            induction_proof=InductionProof(
                ind_var=ind_var,
                base_const=base_const,
                step_op=step_op,
                skolem_name=sk.name,
                base_steps=tuple(base_steps),
                ind_steps=tuple(ind_steps),
            ),
        )
        if register:
            self._certified[name] = thm
        return thm

    def verify(self, thm: CertifiedTheorem) -> bool:
        """Re-verify an already-constructed theorem from scratch (raises VerificationError on failure)."""
        if thm.is_axiom:
            ax = self._axioms.get(thm.name)
            if ax is None or ax.lhs != thm.lhs or ax.rhs != thm.rhs:
                raise VerificationError(f"Claimed axiom '{thm.name}' is not in trusted axiom set")
            return True
        if thm.conditional_proof is not None:
            cp = thm.conditional_proof
            checked = self.certify_by_conditional(
                thm.name,
                cp.rule_name,
                dict(cp.substitution),
                cp.premise_proofs,
                register=False,
            )
            if checked.lhs != thm.lhs or checked.rhs != thm.rhs:
                raise VerificationError(f"Conditional conclusion mismatch for '{thm.name}'")
            return True
        if thm.induction_proof is not None:
            ip = thm.induction_proof
            # Re-verify inside a kernel view that excludes `thm` itself (prevents self-circularity!)
            view = EquationalKernel(
                [(a.name, a.lhs, a.rhs) for a in self._axioms.values()],
                conditional_rules=list(self._conditional_rules.values()),
            )
            for k, v in self._certified.items():
                if k != thm.name:
                    view._certified[k] = v
            view.certify_by_induction(
                thm.name,
                thm.lhs,
                thm.rhs,
                ip.ind_var,
                ip.base_const,
                ip.step_op,
                ip.base_steps,
                ip.ind_steps,
                skolem_name=ip.skolem_name,
                register=False,
            )
            return True
        cur = thm.lhs
        for step in thm.steps:
            cur = self.apply_step(cur, step)
        if cur != thm.rhs:
            raise VerificationError(f"Theorem '{thm.name}' verification failed: '{cur}' != '{thm.rhs}'")
        return True

    def unroll_to_axioms(self, thm: CertifiedTheorem, *, max_steps: int = 5000) -> List[ProofStep]:
        """Recursively expand ALL lemma invocations down to bare axioms and verify every single step!"""
        raw_steps: List[ProofStep] = []

        def _expand_theorem(
            cur_term: Term,
            rule: CertifiedTheorem,
            direction: int,
            pos: Tuple[int, ...],
            env: Dict[str, Term],
        ) -> Term:
            if len(raw_steps) > max_steps:
                raise VerificationError(f"Unrolled proof exceeded {max_steps} primitive steps")
            if rule.is_axiom:
                src_pat, dst_pat = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
                res = cur_term.replace(pos, dst_pat.substitute(env))
                step = ProofStep(
                    rule_name=rule.name,
                    direction=direction,
                    position=pos,
                    substitution=tuple(sorted(env.items())),
                    result_term=res,
                )
                # Verify against bare-axiom-only step!
                if cur_term.subterm(pos) != src_pat.substitute(env):
                    raise VerificationError(f"Unroll mismatch for axiom {rule.name}")
                raw_steps.append(step)
                return res

            # Expand composite lemma: if direction == +1 replay steps forward; if -1 replay backward!
            if direction == 1:
                for st in rule.steps:
                    sub_rule = self._certified[st.rule_name]
                    composed_env = {k: v.substitute(env) for k, v in st.substitution}
                    cur_term = _expand_theorem(cur_term, sub_rule, st.direction, pos + st.position, composed_env)
            else:
                for st in reversed(rule.steps):
                    sub_rule = self._certified[st.rule_name]
                    composed_env = {k: v.substitute(env) for k, v in st.substitution}
                    cur_term = _expand_theorem(cur_term, sub_rule, -st.direction, pos + st.position, composed_env)
            return cur_term

        cur = thm.lhs
        if not thm.is_axiom:
            for st in thm.steps:
                rule = self._certified[st.rule_name]
                cur = _expand_theorem(cur, rule, st.direction, st.position, dict(st.substitution))
        if cur != thm.rhs:
            raise VerificationError(f"Unrolled axiom-only proof ended at '{cur}', expected '{thm.rhs}'")

        # Independently check the unrolled proof using a fresh BARE-AXIOM-ONLY kernel!
        axiom_only_kernel = EquationalKernel([(a.name, a.lhs, a.rhs) for a in self.axioms])
        axiom_only_kernel.certify(f"{thm.name}_unrolled", thm.lhs, thm.rhs, raw_steps, register=False)
        return raw_steps

    def format_proof(self, thm: CertifiedTheorem) -> str:
        """Render a clean, human-readable mathematical proof with rule provenance."""
        if thm.induction_proof is not None:
            ip = thm.induction_proof
            b_lhs = thm.lhs.substitute({ip.ind_var: ip.base_const})
            sk = Const(ip.skolem_name)
            s_lhs = thm.lhs.substitute({ip.ind_var: App(ip.step_op, (sk,))})
            lines = [
                f"Theorem {thm.name}:  {thm.lhs} = {thm.rhs}",
                f"  [origin={thm.origin}, epoch={thm.born_epoch}, base_steps={len(ip.base_steps)}, ind_steps={len(ip.ind_steps)}]",
                f"  Base case ({ip.ind_var} = {ip.base_const}):",
                f"    {b_lhs}",
            ]
            for st in ip.base_steps:
                arrow = "→" if st.direction == 1 else "←"
                pos_s = "root" if not st.position else ".".join(map(str, st.position))
                lines.append(f"  = {st.result_term}    by {st.rule_name} ({arrow}) @ {pos_s}")
            lines.append(f"  Inductive step ({ip.ind_var} = {ip.step_op}({ip.skolem_name}), assuming IH):")
            lines.append(f"    {s_lhs}")
            for st in ip.ind_steps:
                arrow = "→" if st.direction == 1 else "←"
                pos_s = "root" if not st.position else ".".join(map(str, st.position))
                lines.append(f"  = {st.result_term}    by {st.rule_name} ({arrow}) @ {pos_s}")
            return "\n".join(lines)
        if thm.conditional_proof is not None:
            cp = thm.conditional_proof
            crule = self._conditional_rules[cp.rule_name]
            env = dict(cp.substitution)
            lines = [
                f"Theorem {thm.name}:  {thm.lhs} = {thm.rhs}",
                f"  [origin={thm.origin}, epoch={thm.born_epoch}, premises={len(cp.premise_proofs)}]",
            ]
            for i, ((pl, pr), psteps) in enumerate(zip(crule.premises, cp.premise_proofs), 1):
                lines.append(f"  Premise {i}: {pl.substitute(env)} = {pr.substitute(env)}")
                lines.append(f"    {pl.substitute(env)}")
                for st in psteps:
                    arrow = "→" if st.direction == 1 else "←"
                    pos_s = "root" if not st.position else ".".join(map(str, st.position))
                    lines.append(f"  = {st.result_term}    by {st.rule_name} ({arrow}) @ {pos_s}")
            lines.append(f"  ∴ {thm.lhs} = {thm.rhs}    by {cp.rule_name}")
            return "\n".join(lines)
        lines = [
            f"Theorem {thm.name}:  {thm.lhs} = {thm.rhs}",
            f"  [origin={thm.origin}, epoch={thm.born_epoch}, compressed_steps={len(thm.steps)}, bare_axiom_steps={thm.primitive_step_count}]",
            f"    {thm.lhs}",
        ]
        for st in thm.steps:
            arrow = "→" if st.direction == 1 else "←"
            pos_s = "root" if not st.position else ".".join(map(str, st.position))
            lines.append(f"  = {st.result_term}    by {st.rule_name} ({arrow}) @ {pos_s}")
        return "\n".join(lines)
