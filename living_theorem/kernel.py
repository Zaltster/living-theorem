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
class CertifiedTheorem:
    """A kernel-certified equational identity `lhs = rhs` with full provenance."""

    name: str
    lhs: Term
    rhs: Term
    is_axiom: bool
    steps: Tuple[ProofStep, ...] = ()
    born_epoch: int = 0
    origin: str = "axiom"            # "axiom", "goal_proof", "sleep_lemma", "curiosity_discovery"
    primitive_step_count: int = 0    # Length when fully unrolled to bare axioms!

    def __str__(self) -> str:
        return f"{self.name}: {self.lhs} = {self.rhs}"


class VerificationError(Exception):
    """Raised if ANY proof step fails mechanical kernel verification."""


class EquationalKernel:
    """Minimal trusted equational logic verifier.

    Zero learning logic lives here — ONLY sound logical checking. Every theorem certified
    by this kernel is guaranteed to follow strictly from the registered bare axioms.
    """

    def __init__(self, axioms: Sequence[Tuple[str, Term, Term]]) -> None:
        self._axioms: Dict[str, CertifiedTheorem] = {}
        self._certified: Dict[str, CertifiedTheorem] = {}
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

    @property
    def axioms(self) -> List[CertifiedTheorem]:
        return list(self._axioms.values())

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

    def verify(self, thm: CertifiedTheorem) -> bool:
        """Re-verify an already-constructed theorem from scratch (raises VerificationError on failure)."""
        if thm.is_axiom:
            ax = self._axioms.get(thm.name)
            if ax is None or ax.lhs != thm.lhs or ax.rhs != thm.rhs:
                raise VerificationError(f"Claimed axiom '{thm.name}' is not in trusted axiom set")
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
