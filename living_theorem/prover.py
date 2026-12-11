"""Wake-Sleep Self-Growing Theorem Prover & Autonomous Lemma Discovery Engine.

Combines:
  - `EquationalKernel`: tiny 100% sound mechanical verifier (zero hallucinations possible)
  - `LivingTheoremCortex`: gradient-free self-growing prototype manifold, Watkins' Q(lambda)
    rule guidance, temporal `SEQ` macro-tactics, MDL sleep compression, & active forgetting
  - Bidirectional Guided Proof Search: expands from both LHS and RHS using cortical guidance
    and reconstructs exact forward `ProofStep` chains independently verified by the kernel
  - Autonomous Curiosity Discovery: discovers and certifies non-trivial simplifying lemmas
    from bare axioms alone without being told which lemmas to prove!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .cortex import (
    LivingTheoremCortex,
    SleepReport,
    encode_proof_state,
    structural_distance,
)
from .egraph import egraph_prove
from .genome import Genome
from .kernel import (
    App,
    CertifiedTheorem,
    Const,
    EquationalKernel,
    ProofStep,
    Term,
    Var,
    canonicalize_equation,
    equation_key,
    match_pattern,
    unify,
)
from .theories import TheoremGoal, Theory


@dataclass
class ProofAttempt:
    goal_name: str
    solved: bool
    theorem: Optional[CertifiedTheorem]
    expansions: int
    elapsed_sec: float
    compressed_steps: int = 0
    bare_axiom_steps: int = 0
    unroll_verified: bool = False


@dataclass
class DiscoveryGenerationReport:
    generation: int
    seeds_explored: int
    discovered: List[CertifiedTheorem]
    sleep_report: SleepReport
    elapsed_sec: float


def _is_symmetric_rule(rule: CertifiedTheorem) -> bool:
    """True for self-symmetric rules like commutativity `x + y = y + x` (avoids 2x wasted branching)."""
    return canonicalize_equation(rule.lhs, rule.rhs) == canonicalize_equation(rule.rhs, rule.lhs)


def _count_var(term: Term, var_name: str) -> int:
    """Count total occurrences of `var_name` inside `term`."""
    if isinstance(term, Var):
        return 1 if term.name == var_name else 0
    if isinstance(term, App):
        return sum(_count_var(a, var_name) for a in term.args)
    return 0


def _canonicalize_term(term: Term) -> Term:
    """Rename variables deterministically in left-to-right order of first appearance (x, y, z, ...)."""
    names = ["x", "y", "z", "w"]
    mapping: Dict[str, Term] = {}
    for v in term.variables():
        if v not in mapping:
            idx = len(mapping)
            mapping[v] = Var(names[idx] if idx < len(names) else f"v{idx}")
    return term.substitute(mapping)


def enumerate_signature_terms(
    theory: Theory,
    *,
    max_size: int = 5,
    max_vars: int = 2,
    canonical_vars_only: bool = True,
) -> List[Term]:
    """Mechanically enumerate compact ASTs strictly from the theory's signature (zero hints!)."""
    var_names = ["x", "y", "z"][:max_vars]
    by_size: Dict[int, List[Term]] = {1: []}
    seen: set[Term] = set()

    def _add(sz: int, t: Term) -> None:
        key_t = _canonicalize_term(t) if canonical_vars_only else t
        if key_t not in seen and len(key_t.variables()) <= max_vars:
            seen.add(key_t)
            by_size.setdefault(sz, []).append(key_t)

    for c in theory.constants:
        _add(1, c)
    for vn in var_names:
        _add(1, Var(vn))

    for sz in range(2, max_size + 1):
        by_size.setdefault(sz, [])
        # Unary ops: 1 + (sz - 1)
        for op in theory.unary_ops:
            for sub in by_size.get(sz - 1, []):
                _add(sz, App(op, (sub,)))
        # Binary ops: 1 + left_sz + right_sz == sz
        for op in theory.binary_ops:
            for l_sz in range(1, sz - 1):
                r_sz = sz - 1 - l_sz
                for lt in by_size.get(l_sz, []):
                    for rt in by_size.get(r_sz, []):
                        _add(sz, App(op, (lt, rt)))

    out: List[Term] = []
    for sz in range(1, max_size + 1):
        items = by_size.get(sz, [])
        items.sort(key=lambda t: (len(t.variables()) == 0, str(t)))
        out.extend(items)
    return out


def is_reducible_shrinking(term: Term, rules: Sequence[CertifiedTheorem]) -> bool:
    """True if `term` can immediately shrink in 1 step using any active rule (already known!)."""
    for pos in term.positions():
        sub = term.subterm(pos)
        for rule in rules:
            for direction in (1, -1):
                src, dst = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
                if not (set(dst.variables()) <= set(src.variables())):
                    continue
                bindings = match_pattern(src, sub)
                if bindings is None:
                    continue
                rep = dst.substitute(bindings)
                if rep.size < sub.size:
                    return True
    return False


def is_subsumed(lhs: Term, rhs: Term, rules: Sequence[CertifiedTheorem]) -> bool:
    """Logical novelty filter: reject equations already derivable as a 1-step rewrite or
    direct substitution instance of an existing axiom/lemma (eliminates trivial tautologies)."""
    if lhs == rhs:
        return True
    key = equation_key(lhs, rhs)
    for rule in rules:
        if equation_key(rule.lhs, rule.rhs) == key:
            return True
        # Check direct root substitution instance in either orientation
        for r_l, r_r in ((rule.lhs, rule.rhs), (rule.rhs, rule.lhs)):
            b = match_pattern(r_l, lhs)
            if b is not None and r_r.substitute(b) == rhs:
                return True
            b2 = match_pattern(r_l, rhs)
            if b2 is not None and r_r.substitute(b2) == lhs:
                return True
        # Check 1-step subterm rewrite lhs -> rhs (e.g. congruence wrapper around existing rule)
        for pos in lhs.positions():
            sub = lhs.subterm(pos)
            for r_l, r_r in ((rule.lhs, rule.rhs), (rule.rhs, rule.lhs)):
                if not (set(r_r.variables()) <= set(r_l.variables())):
                    continue
                b = match_pattern(r_l, sub)
                if b is not None and lhs.replace(pos, r_r.substitute(b)) == rhs:
                    return True
    return False


def _collect_instantiation_terms(cur: Term, target: Term, theory: Theory) -> List[Term]:
    """Small, principled candidate pool for instantiating free variables in reverse rules."""
    pool: List[Term] = []
    seen: set[Term] = set()

    def _add(t: Term) -> None:
        if t not in seen and t.size <= 5:
            seen.add(t)
            pool.append(t)

    def _walk(t: Term) -> None:
        _add(t)
        if isinstance(t, App):
            for a in t.args:
                _walk(a)

    _walk(cur)
    _walk(target)
    for c in theory.constants:
        _add(c)
    # Include unary wraps (e.g., inv(x), ¬x) of variables/non-constant compact subterms
    base_items = list(pool)
    for op in theory.unary_ops:
        for t in base_items:
            if t.size <= 3 and not isinstance(t, Const):
                _add(App(op, (t,)))
    # Include compact 2-variable binary combinations (e.g., x + y) for algebraic cancellation bridges
    goal_vars = [t for t in base_items if isinstance(t, Var)][:2]
    if len(goal_vars) == 2:
        for op in theory.binary_ops:
            _add(App(op, (goal_vars[0], goal_vars[1])))
    # Prioritize variables & subterms appearing in (cur, target) before bare constants
    pool.sort(key=lambda t: (isinstance(t, Const), t.size, str(t)))
    return pool[:18]


def generate_rewrites(
    cur: Term,
    target: Term,
    rules: Sequence[CertifiedTheorem],
    theory: Theory,
    *,
    max_term_size: int = 19,
    allow_expanding_reverse: bool = True,
) -> List[ProofStep]:
    """Generate all sound 1-step equational rewrites of `cur` using `rules`."""
    steps: List[ProofStep] = []
    seen_results: set[Tuple[Term, str, int]] = set()
    inst_pool: Optional[List[Term]] = None
    positions = cur.positions()

    for rule in rules:
        dirs = (1,) if _is_symmetric_rule(rule) else (1, -1)
        for direction in dirs:
            src_pat, dst_pat = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
            src_vars = set(src_pat.variables())
            dst_vars = set(dst_pat.variables())
            free_vars = sorted(dst_vars - src_vars)

            # Restrict strongly expanding variable-introducing rewrites to concise positions
            if free_vars and not allow_expanding_reverse:
                continue
            if len(free_vars) > 2:
                continue
            # Universal algebraic pruning: never reverse a linear-free-var absorbing/projection rule
            # (e.g. 0 -> x*0, 1 -> x|1, x -> x|(x&y), x -> K x y) with arbitrary terms.
            # Exception: for a bare 2-op axiom (like Lattice absorption `x -> x ∧ (x ∨ y)`), allow
            # self-instantiating the single free var with an already-bound var (zero branching blowup!).
            linear_free = bool(free_vars) and any(_count_var(dst_pat, fv) < 2 for fv in free_vars)
            if linear_free:
                if not (rule.is_axiom and len(free_vars) == 1 and isinstance(src_pat, Var)):
                    continue

            for pos in positions:
                sub = cur.subterm(pos)
                # Avoid blowing up already-deep subterms with variable-introducing rules
                if free_vars and len(pos) > 2:
                    continue
                # Avoid introducing `t * e` on deeply nested constants when `id_r` reverse fires
                if direction == -1 and isinstance(src_pat, Var) and len(pos) > 1:
                    continue

                bindings = match_pattern(src_pat, sub)
                if bindings is None:
                    continue

                if not free_vars:
                    rep = dst_pat.substitute(bindings)
                    res = cur.replace(pos, rep)
                    if res != cur and res.size <= max_term_size:
                        sig = (res, rule.name, direction)
                        if sig not in seen_results:
                            seen_results.add(sig)
                            steps.append(
                                ProofStep(
                                    rule_name=rule.name,
                                    direction=direction,
                                    position=pos,
                                    substitution=tuple(sorted(bindings.items())),
                                    result_term=res,
                                )
                            )
                else:
                    if inst_pool is None:
                        inst_pool = _collect_instantiation_terms(cur, target, theory)
                    if len(free_vars) == 1:
                        fv = free_vars[0]
                        cands = list(bindings.values())[:2] if linear_free else inst_pool
                        for cand in cands:
                            env = dict(bindings)
                            env[fv] = cand
                            rep = dst_pat.substitute(env)
                            res = cur.replace(pos, rep)
                            if res != cur and res.size <= max_term_size:
                                sig = (res, rule.name, direction)
                                if sig not in seen_results:
                                    seen_results.add(sig)
                                    steps.append(
                                        ProofStep(
                                            rule_name=rule.name,
                                            direction=direction,
                                            position=pos,
                                            substitution=tuple(sorted(env.items())),
                                            result_term=res,
                                        )
                                    )
                    elif len(free_vars) == 2:
                        # For 2-free-var reverse lemmas (e.g., `e -> (x*y)*(y^-1*x^-1)`),
                        # instantiate using actual variables present in (cur, target) first!
                        vars_only = [t for t in inst_pool if isinstance(t, Var)]
                        var_cands = vars_only[:4] if vars_only else [t for t in inst_pool if t.size <= 2][:4]
                        fv0, fv1 = free_vars
                        for c0 in var_cands:
                            for c1 in var_cands:
                                env = dict(bindings)
                                env[fv0] = c0
                                env[fv1] = c1
                                rep = dst_pat.substitute(env)
                                res = cur.replace(pos, rep)
                                if res != cur and res.size <= max_term_size:
                                    sig = (res, rule.name, direction)
                                    if sig not in seen_results:
                                        seen_results.add(sig)
                                        steps.append(
                                            ProofStep(
                                                rule_name=rule.name,
                                                direction=direction,
                                                position=pos,
                                                substitution=tuple(sorted(env.items())),
                                                result_term=res,
                                            )
                                        )
    return steps


def _reconstruct_bidirectional_proof(
    lhs: Term,
    rhs: Term,
    meet_term: Term,
    fwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]],
    bwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]],
) -> List[ProofStep]:
    """Join forward path `lhs -> ... -> meet` and reversed backward path `meet -> ... -> rhs`."""
    fwd_steps: List[ProofStep] = []
    cur: Optional[Term] = meet_term
    while cur is not None:
        parent, step = fwd_parents[cur]
        if step is not None:
            fwd_steps.append(step)
        cur = parent
    fwd_steps.reverse()

    # Walk from meet_term back to rhs, flipping each backward ProofStep cleanly into a forward ProofStep!
    bwd_as_fwd: List[ProofStep] = []
    cur = meet_term
    while cur is not None:
        parent, step = bwd_parents[cur]
        if step is not None and parent is not None:
            bwd_as_fwd.append(
                ProofStep(
                    rule_name=step.rule_name,
                    direction=-step.direction,
                    position=step.position,
                    substitution=step.substitution,
                    result_term=parent,
                )
            )
        cur = parent

    return fwd_steps + bwd_as_fwd


class LivingTheoremProver:
    """Self-growing, gradient-free wake-sleep theorem prover & autonomous lemma discoverer."""

    def __init__(
        self,
        theory: Theory,
        genome: Optional[Genome] = None,
        *,
        seed: int = 0,
    ) -> None:
        self.theory = theory
        self.genome = genome or Genome()
        self.kernel = EquationalKernel(theory.axioms, conditional_rules=theory.conditional_rules)
        self.cortex = LivingTheoremCortex(self.genome, seed=seed)
        for ax in self.kernel.axioms:
            self.cortex.register_axiom(ax)
        self.proven_theorems: Dict[str, CertifiedTheorem] = {}
        self._discovery_counter: int = 0

    def _is_pure_equational(self, thm: CertifiedTheorem, _seen: Optional[set] = None) -> bool:
        """True if `thm` and all its transitive dependencies use pure equational rewrites only."""
        if thm.is_axiom:
            return True
        if thm.induction_proof is not None or thm.conditional_proof is not None:
            return False
        seen = set() if _seen is None else _seen
        if thm.name in seen:
            return True
        seen.add(thm.name)
        for st in thm.steps:
            sub = self.kernel.get_theorem(st.rule_name)
            if sub is None or not self._is_pure_equational(sub, seen):
                return False
        return True

    def _verify_and_count(self, thm: CertifiedTheorem, verify_unroll: bool) -> Tuple[int, bool]:
        """Mechanically verify `thm`: full bare-axiom unroll if pure equational, else `kernel.verify()`."""
        if not verify_unroll:
            return thm.primitive_step_count, False
        if self._is_pure_equational(thm):
            unrolled = self.kernel.unroll_to_axioms(thm)
            return len(unrolled), True
        self.kernel.verify(thm)
        return thm.primitive_step_count, True

    def _solve_equational_raw(
        self,
        lhs: Term,
        rhs: Term,
        rules: Sequence[CertifiedTheorem],
        *,
        budget: int,
        scorer: Callable[[np.ndarray, str, int], float],
        allow_egraph: bool = True,
        egraph_max_nodes: int = 4500,
    ) -> Tuple[Optional[List[ProofStep]], int, Optional[Term], Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]]]:
        """Core equational solver: bidirectional cortical A* search + Proof-Producing E-Graph fallback."""
        if lhs == rhs:
            return [], 0, None, {lhs: (None, None)}

        g = self.genome
        fwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {lhs: (None, None)}
        bwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {rhs: (None, None)}
        fwd_depth: Dict[Term, int] = {lhs: 0}
        bwd_depth: Dict[Term, int] = {rhs: 0}

        tie = 0
        fwd_pq: List[Tuple[float, int, int, Term, Optional[Tuple[str, int]]]] = [
            (structural_distance(lhs, rhs), 0, tie, lhs, None)
        ]
        tie += 1
        bwd_pq: List[Tuple[float, int, int, Term, Optional[Tuple[str, int]]]] = [
            (structural_distance(rhs, lhs), 0, tie, rhs, None)
        ]
        tie += 1

        expansions = 0
        meet_term: Optional[Term] = None
        best_failed_fwd: Optional[Term] = None
        best_failed_dist = 1e9
        effective_max_size = max(g.max_term_size, lhs.size + 8, rhs.size + 8)

        while expansions < budget and (fwd_pq or bwd_pq):
            expand_fwd = bool(fwd_pq) and (not bwd_pq or len(fwd_parents) <= len(bwd_parents))
            pq = fwd_pq if expand_fwd else bwd_pq
            own_parents = fwd_parents if expand_fwd else bwd_parents
            own_depth = fwd_depth if expand_fwd else bwd_depth
            other_parents = bwd_parents if expand_fwd else fwd_parents
            target = rhs if expand_fwd else lhs

            _, depth, _, cur, last_act = heapq.heappop(pq)
            expansions += 1

            state_vec = encode_proof_state(cur, target)
            rewrites = generate_rewrites(
                cur,
                target,
                rules,
                self.theory,
                max_term_size=effective_max_size,
            )

            for st in rewrites:
                nxt = st.result_term
                if nxt in own_parents:
                    continue
                own_parents[nxt] = (cur, st)
                own_depth[nxt] = depth + 1

                if nxt in other_parents:
                    meet_term = nxt
                    break

                dist = structural_distance(nxt, target)
                if expand_fwd and dist < best_failed_dist:
                    best_failed_dist = dist
                    best_failed_fwd = nxt

                q_val = scorer(state_vec, st.rule_name, st.direction)
                m_bonus = self._macro_bonus(last_act, (st.rule_name, st.direction))
                rnode = self.cortex.rules.get(st.rule_name)
                if rnode is None or rnode.is_pinned or nxt.size > cur.size:
                    lemma_bonus = 0.0
                else:
                    lemma_bonus = min(1.5, 0.28 * np.log1p(rnode.compression_ratio))
                simp_bonus = g.curiosity_weight * max(-1.0, min(2.0, (cur.size - nxt.size) * 0.45))
                prio = 0.65 * dist + 1.85 * (depth + 1) - 1.10 * q_val - m_bonus - lemma_bonus - simp_bonus

                heapq.heappush(pq, (prio, depth + 1, tie, nxt, (st.rule_name, st.direction)))
                tie += 1

            if meet_term is not None:
                break

        if meet_term is not None:
            raw_steps = _reconstruct_bidirectional_proof(lhs, rhs, meet_term, fwd_parents, bwd_parents)
            return raw_steps, expansions, None, fwd_parents

        if allow_egraph and g.use_egraph:
            eg_steps, eg_applied = egraph_prove(
                lhs,
                rhs,
                rules,
                score_rule=lambda rn, rd: self.cortex.global_rule_q.get((rn, rd), 0.0),
                max_iters=8,
                max_nodes=egraph_max_nodes,
                max_term_size=max(g.max_term_size, lhs.size + 12, rhs.size + 12),
            )
            if eg_steps is not None:
                return eg_steps, expansions + eg_applied, None, fwd_parents

        return None, expansions, best_failed_fwd, fwd_parents

    def _try_conditional_proof(
        self,
        goal: TheoremGoal,
        rules: Sequence[CertifiedTheorem],
        scorer: Callable[[np.ndarray, str, int], float],
        *,
        budget: int,
        verify_unroll: bool,
    ) -> Tuple[Optional[CertifiedTheorem], int]:
        """Attempt to prove `goal` by matching any registered Horn `ConditionalRule` and proving all premises."""
        total_exp = 0
        for crule in self.kernel.conditional_rules:
            for swapped in (False, True):
                g_l, g_r = (goal.rhs, goal.lhs) if swapped else (goal.lhs, goal.rhs)
                env = match_pattern(crule.lhs, g_l)
                if env is None:
                    continue
                env = match_pattern(crule.rhs, g_r, env)
                if env is None:
                    continue
                # Ensure all variables appearing in premises are bound by `env`
                prem_vars = {v for pl, pr in crule.premises for v in pl.variables() + pr.variables()}
                if not (prem_vars <= set(env.keys())):
                    continue
                premise_proofs: List[List[ProofStep]] = []
                all_ok = True
                for pl, pr in crule.premises:
                    wl, wr = pl.substitute(env), pr.substitute(env)
                    p_steps, p_exp, _, _ = self._solve_equational_raw(
                        wl, wr, rules, budget=max(120, budget // 2), scorer=scorer, allow_egraph=True, egraph_max_nodes=2500
                    )
                    total_exp += p_exp
                    if p_steps is None:
                        all_ok = False
                        break
                    premise_proofs.append(p_steps)
                if not all_ok:
                    continue
                if not swapped:
                    thm = self.kernel.certify_by_conditional(
                        goal.name,
                        crule.name,
                        env,
                        premise_proofs,
                        born_epoch=self.cortex.epoch,
                        register=True,
                    )
                    return thm, total_exp
                else:
                    # Certify swapped conclusion under helper name, then flip symmetrically in 1 step!
                    helper_name = f"__cond_{goal.name}"
                    self.kernel.certify_by_conditional(
                        helper_name,
                        crule.name,
                        env,
                        premise_proofs,
                        born_epoch=self.cortex.epoch,
                        register=True,
                    )
                    flip_step = ProofStep(
                        rule_name=helper_name,
                        direction=-1,
                        position=(),
                        substitution=(),
                        result_term=goal.rhs,
                    )
                    thm = self.kernel.certify(
                        goal.name,
                        goal.lhs,
                        goal.rhs,
                        [flip_step],
                        born_epoch=self.cortex.epoch,
                        origin=f"conditional:{crule.name}",
                        register=True,
                    )
                    return thm, total_exp
        return None, total_exp

    def _try_induction_proof(
        self,
        goal: TheoremGoal,
        rules: Sequence[CertifiedTheorem],
        scorer: Callable[[np.ndarray, str, int], float],
        *,
        budget: int,
    ) -> Tuple[Optional[CertifiedTheorem], int]:
        """Attempt Skolem-isolated structural induction over variables in `goal` (rightmost var first)."""
        if self.theory.induction_schema is None:
            return None, 0
        base_const, step_op = self.theory.induction_schema
        # Try rightmost variable first (matches recursive right-argument definitions like x + S(y))
        cand_vars: List[str] = []
        for vn in reversed(goal.lhs.variables() + goal.rhs.variables()):
            if vn not in cand_vars:
                cand_vars.append(vn)

        total_exp = 0
        for ind_var in cand_vars:
            base_lhs = goal.lhs.substitute({ind_var: base_const})
            base_rhs = goal.rhs.substitute({ind_var: base_const})
            base_steps, b_exp, _, _ = self._solve_equational_raw(
                base_lhs,
                base_rhs,
                rules,
                budget=min(180, budget),
                scorer=scorer,
                allow_egraph=True,
                egraph_max_nodes=1200,
            )
            total_exp += b_exp
            if base_steps is None:
                continue

            # Build strictly Skolem-isolated child kernel carrying IH: P(sk)
            try:
                _, sk, ih = self.kernel.make_induction_step_kernel(goal.lhs, goal.rhs, ind_var)
            except Exception:
                continue
            step_term = App(step_op, (sk,))
            step_lhs = goal.lhs.substitute({ind_var: step_term})
            step_rhs = goal.rhs.substitute({ind_var: step_term})
            ind_steps, s_exp, _, _ = self._solve_equational_raw(
                step_lhs,
                step_rhs,
                list(rules) + [ih],
                budget=min(320, budget),
                scorer=scorer,
                allow_egraph=True,
                egraph_max_nodes=2400,
            )
            total_exp += s_exp
            if ind_steps is None:
                continue

            thm = self.kernel.certify_by_induction(
                goal.name,
                goal.lhs,
                goal.rhs,
                ind_var,
                base_const,
                step_op,
                base_steps,
                ind_steps,
                skolem_name=sk.name,
                born_epoch=self.cortex.epoch,
                register=True,
            )
            return thm, total_exp
        return None, total_exp

    def _macro_bonus(self, prev_action: Optional[Tuple[str, int]], next_action: Tuple[str, int]) -> float:
        if not self.genome.use_macro_tactics or prev_action is None:
            return 0.0
        bonus = 0.0
        for chunk in self.cortex.macros.values():
            if len(chunk.sequence) == 2 and chunk.sequence[0] == prev_action and chunk.sequence[1] == next_action:
                bonus = max(bonus, 0.45 * min(3.0, chunk.utility))
        return bonus

    def prove(
        self,
        goal: TheoremGoal,
        *,
        max_expansions: Optional[int] = None,
        learn: bool = True,
        verify_unroll: bool = True,
        custom_scorer: Optional[Callable[[np.ndarray, str, int], float]] = None,
    ) -> ProofAttempt:
        """Attempt to prove `goal.lhs = goal.rhs` via cortical-guided bidirectional search,
        Proof-Producing E-Graph, Horn conditional deduction, and structural induction."""
        t0 = time.perf_counter()
        g = self.genome
        budget = g.max_search_steps if max_expansions is None else max_expansions
        rules = self.cortex.active_rules()
        scorer = custom_scorer if custom_scorer is not None else self.cortex.score_action

        if goal.lhs == goal.rhs:
            thm = self.kernel.certify(goal.name, goal.lhs, goal.rhs, (), born_epoch=self.cortex.epoch, origin="goal_proof")
            return ProofAttempt(goal.name, True, thm, 0, time.perf_counter() - t0, 0, 0, True)

        # On inductive theories, try a crisp direct pass first before engaging structural induction
        direct_budget = min(budget, 90) if self.theory.induction_schema is not None else budget
        allow_direct_eg = self.theory.induction_schema is None
        raw_steps, expansions, best_failed_fwd, fwd_parents = self._solve_equational_raw(
            goal.lhs,
            goal.rhs,
            rules,
            budget=direct_budget,
            scorer=scorer,
            allow_egraph=allow_direct_eg,
        )

        if raw_steps is not None:
            origin = "egraph_proof" if expansions > direct_budget else "goal_proof"
            thm = self.kernel.certify(
                goal.name,
                goal.lhs,
                goal.rhs,
                raw_steps,
                born_epoch=self.cortex.epoch,
                origin=origin,
                register=True,
            )
            bare_steps, unroll_ok = self._verify_and_count(thm, verify_unroll)
            self.proven_theorems[goal.name] = thm

            if learn:
                traj: List[Tuple[np.ndarray, str, int]] = []
                c_term = goal.lhs
                for st in raw_steps:
                    traj.append((encode_proof_state(c_term, goal.rhs), st.rule_name, st.direction))
                    c_term = st.result_term
                self.cortex.reinforce_trajectory(traj, reward=1.0)
                self.cortex.record_verified_proof(thm, candidate_for_library=True)

            return ProofAttempt(
                goal_name=goal.name,
                solved=True,
                theorem=thm,
                expansions=expansions,
                elapsed_sec=time.perf_counter() - t0,
                compressed_steps=len(raw_steps),
                bare_axiom_steps=bare_steps,
                unroll_verified=unroll_ok,
            )

        # Try Horn Conditional Rule deduction if theory declares conditional rules!
        if self.kernel.conditional_rules:
            c_thm, c_exp = self._try_conditional_proof(
                goal, rules, scorer, budget=budget, verify_unroll=verify_unroll
            )
            expansions += c_exp
            if c_thm is not None:
                bare_steps, unroll_ok = self._verify_and_count(c_thm, verify_unroll)
                self.proven_theorems[goal.name] = c_thm
                if learn:
                    self.cortex.record_verified_proof(c_thm, candidate_for_library=True)
                n_steps = (
                    sum(len(ps) for ps in c_thm.conditional_proof.premise_proofs)
                    if c_thm.conditional_proof is not None
                    else len(c_thm.steps)
                )
                return ProofAttempt(
                    goal_name=goal.name,
                    solved=True,
                    theorem=c_thm,
                    expansions=expansions,
                    elapsed_sec=time.perf_counter() - t0,
                    compressed_steps=max(1, n_steps),
                    bare_axiom_steps=bare_steps,
                    unroll_verified=unroll_ok,
                )

        # Try Skolem-isolated Structural Induction if theory declares an induction schema!
        if self.theory.induction_schema is not None:
            i_thm, i_exp = self._try_induction_proof(goal, rules, scorer, budget=budget)
            expansions += i_exp
            if i_thm is not None:
                bare_steps, unroll_ok = self._verify_and_count(i_thm, verify_unroll)
                self.proven_theorems[goal.name] = i_thm
                if learn:
                    # Reinforce base & inductive trajectories in cortex!
                    if i_thm.induction_proof is not None:
                        ip = i_thm.induction_proof
                        b_cur = goal.lhs.substitute({ip.ind_var: ip.base_const})
                        b_tgt = goal.rhs.substitute({ip.ind_var: ip.base_const})
                        b_traj = []
                        for st in ip.base_steps:
                            b_traj.append((encode_proof_state(b_cur, b_tgt), st.rule_name, st.direction))
                            b_cur = st.result_term
                        if b_traj:
                            self.cortex.reinforce_trajectory(b_traj, reward=1.0)
                    self.cortex.record_verified_proof(i_thm, candidate_for_library=True)
                n_steps = (
                    len(i_thm.induction_proof.base_steps) + len(i_thm.induction_proof.ind_steps)
                    if i_thm.induction_proof is not None
                    else 0
                )
                return ProofAttempt(
                    goal_name=goal.name,
                    solved=True,
                    theorem=i_thm,
                    expansions=expansions,
                    elapsed_sec=time.perf_counter() - t0,
                    compressed_steps=n_steps,
                    bare_axiom_steps=bare_steps,
                    unroll_verified=unroll_ok,
                )

        # Failed attempt: deliver negative dopamine (-0.5) on best explored dead-end trajectory
        if learn and best_failed_fwd is not None:
            dead_traj: List[Tuple[np.ndarray, str, int]] = []
            c_node: Optional[Term] = best_failed_fwd
            while c_node is not None:
                par, st = fwd_parents[c_node]
                if par is not None and st is not None:
                    dead_traj.append((encode_proof_state(par, goal.rhs), st.rule_name, st.direction))
                c_node = par
            dead_traj.reverse()
            if dead_traj:
                self.cortex.reinforce_trajectory(dead_traj, reward=-0.5)

        return ProofAttempt(
            goal_name=goal.name,
            solved=False,
            theorem=None,
            expansions=expansions,
            elapsed_sec=time.perf_counter() - t0,
        )

    def autonomous_curiosity_discover(self, seed_terms: Sequence[Term], *, max_depth: int = 4) -> List[CertifiedTheorem]:
        """Unsupervised curiosity phase: explore simplifying equational identities from seed terms
        WITHOUT being told any target RHS, certify them in the kernel, and queue them for sleep!"""
        discovered: List[CertifiedTheorem] = []
        rules = self.cortex.active_rules()
        known_keys = set(self.cortex._rule_keys.keys())

        for start in seed_terms:
            parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {start: (None, None)}
            frontier: List[Tuple[int, Term]] = [(0, start)]
            best_simple: Optional[Term] = None

            idx = 0
            while idx < len(frontier) and idx < 45:
                dep, cur = frontier[idx]
                idx += 1
                if dep >= max_depth:
                    continue
                for st in generate_rewrites(
                    cur,
                    start,
                    rules,
                    self.theory,
                    max_term_size=min(14, self.genome.max_term_size),
                    allow_expanding_reverse=(dep < 2),
                ):
                    nxt = st.result_term
                    if nxt in parents:
                        continue
                    parents[nxt] = (cur, st)
                    if nxt.size < start.size:
                        if best_simple is None or nxt.size < best_simple.size:
                            best_simple = nxt
                    if len(frontier) < 45:
                        frontier.append((dep + 1, nxt))

            if best_simple is not None and best_simple != start:
                # Reconstruct certified proof start -> ... -> best_simple
                steps: List[ProofStep] = []
                c: Optional[Term] = best_simple
                while c is not None:
                    p, st = parents[c]
                    if st is not None:
                        steps.append(st)
                    c = p
                steps.reverse()
                key = equation_key(start, best_simple)
                if key not in known_keys and len(steps) >= 2:
                    known_keys.add(key)
                    self._discovery_counter += 1
                    name = f"disc_{self._discovery_counter}"
                    thm = self.kernel.certify(
                        name,
                        start,
                        best_simple,
                        steps,
                        born_epoch=self.cortex.epoch,
                        origin="curiosity_discovery",
                        register=True,
                    )
                    self.cortex.record_verified_proof(thm, candidate_for_library=True)
                    discovered.append(thm)
        return discovered

    def _normalize_with_proof(
        self,
        term: Term,
        rules: Sequence[CertifiedTheorem],
        *,
        max_steps: int = 18,
    ) -> Tuple[Term, List[ProofStep]]:
        """Greedily shrink `term` using active rules while recording exact kernel-verifiable ProofSteps."""
        cur = term
        steps: List[ProofStep] = []
        for _ in range(max_steps):
            changed = False
            for pos in cur.positions():
                sub = cur.subterm(pos)
                for rule in rules:
                    dirs = (1,) if _is_symmetric_rule(rule) else (1, -1)
                    for direction in dirs:
                        src, dst = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
                        if not (set(dst.variables()) <= set(src.variables())):
                            continue
                        b = match_pattern(src, sub)
                        if b is None:
                            continue
                        rep = dst.substitute(b)
                        if rep.size < sub.size:
                            nxt = cur.replace(pos, rep)
                            steps.append(
                                ProofStep(
                                    rule_name=rule.name,
                                    direction=direction,
                                    position=pos,
                                    substitution=tuple(sorted(b.items())),
                                    result_term=nxt,
                                )
                            )
                            cur = nxt
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if not changed:
                break
        return cur, steps

    @staticmethod
    def _reverse_proof_steps(start: Term, steps: Sequence[ProofStep]) -> List[ProofStep]:
        """Reverse a forward chain `start -> ... -> end` into a valid chain `end -> ... -> start`."""
        terms: List[Term] = [start] + [st.result_term for st in steps]
        rev: List[ProofStep] = []
        for idx in range(len(steps) - 1, -1, -1):
            st = steps[idx]
            rev.append(
                ProofStep(
                    rule_name=st.rule_name,
                    direction=-st.direction,
                    position=st.position,
                    substitution=st.substitution,
                    result_term=terms[idx],
                )
            )
        return rev

    @staticmethod
    def _alpha_rename_proof(
        lhs: Term,
        rhs: Term,
        steps: Sequence[ProofStep],
    ) -> Tuple[Term, Term, List[ProofStep]]:
        """Alpha-rename variables cleanly to canonical `x, y, z, w, ...` across theorem + every step."""
        names = ["x", "y", "z", "w", "u", "v"]
        mapping: Dict[str, Term] = {}
        all_vars = lhs.variables() + rhs.variables()
        for st in steps:
            all_vars.extend(st.result_term.variables())
            for _, vt in st.substitution:
                all_vars.extend(vt.variables())
        for vn in all_vars:
            if vn not in mapping:
                idx = len(mapping)
                mapping[vn] = Var(names[idx] if idx < len(names) else f"v{idx}")
        new_lhs = lhs.substitute(mapping)
        new_rhs = rhs.substitute(mapping)
        new_steps = [
            ProofStep(
                rule_name=st.rule_name,
                direction=st.direction,
                position=st.position,
                substitution=tuple(sorted((k, v.substitute(mapping)) for k, v in st.substitution)),
                result_term=st.result_term.substitute(mapping),
            )
            for st in steps
        ]
        return new_lhs, new_rhs, new_steps

    def discover_critical_pairs(
        self,
        *,
        max_new: int = 6,
        verify_unroll: bool = True,
    ) -> List[CertifiedTheorem]:
        """Knuth-Bendix Critical-Pair Discovery: overlap active rules via Robinson MGU unification,
        normalize both branches with recorded ProofSteps, and certify novel irreducible laws!"""
        rules = self.cortex.active_rules()
        known_keys = set(self.cortex._rule_keys.keys())
        discovered: List[CertifiedTheorem] = []

        # Build compact non-expanding oriented rule views: (rule, dir, src, dst)
        oriented: List[Tuple[CertifiedTheorem, int, Term, Term]] = []
        for r in rules:
            if r.lhs.size + r.rhs.size > self.genome.max_lemma_size:
                continue
            dirs = (1,) if _is_symmetric_rule(r) else (1, -1)
            for d in dirs:
                src, dst = (r.lhs, r.rhs) if d == 1 else (r.rhs, r.lhs)
                if isinstance(src, Var) or isinstance(src, Const):
                    continue
                if dst.size <= src.size and set(dst.variables()) <= set(src.variables()):
                    oriented.append((r, d, src, dst))

        for r1, d1, s1, t1 in oriented:
            if len(discovered) >= max_new:
                break
            vars1 = list(set(s1.variables() + t1.variables()))
            map1 = {v: Var(f"a_{v}") for v in vars1}
            s1_a, t1_a = s1.substitute(map1), t1.substitute(map1)

            for pos in s1_a.positions():
                if len(discovered) >= max_new:
                    break
                sub1 = s1_a.subterm(pos)
                if isinstance(sub1, Var):
                    continue
                for r2, d2, s2, t2 in oriented:
                    if len(discovered) >= max_new:
                        break
                    if r1.name == r2.name and d1 == d2 and pos == ():
                        continue
                    if _is_symmetric_rule(r1) and _is_symmetric_rule(r2):
                        continue
                    vars2 = list(set(s2.variables() + t2.variables()))
                    map2 = {v: Var(f"b_{v}") for v in vars2}
                    s2_b, t2_b = s2.substitute(map2), t2.substitute(map2)

                    mgu = unify(sub1, s2_b)
                    if mgu is None:
                        continue

                    overlap = s1_a.substitute(mgu)
                    if overlap.size > 11:
                        continue
                    env1 = {v: map1[v].substitute(mgu) for v in vars1}
                    env2 = {v: map2[v].substitute(mgu) for v in vars2}

                    branch_a = t1_a.substitute(mgu)
                    branch_b = overlap.replace(pos, t2_b.substitute(mgu))
                    if branch_a == branch_b:
                        continue

                    # Normalize both branches using active shrinking rules (recording exact steps!)
                    norm_a, steps_a = self._normalize_with_proof(branch_a, rules)
                    norm_b, steps_b = self._normalize_with_proof(branch_b, rules)
                    if norm_a == norm_b:
                        continue
                    if norm_a.size + norm_b.size > self.genome.max_lemma_size:
                        continue

                    # Build exact proof: norm_a -> ... -> branch_a -> overlap -> branch_b -> ... -> norm_b
                    mid_steps = [
                        ProofStep(r1.name, -d1, (), tuple(sorted(env1.items())), overlap),
                        ProofStep(r2.name, d2, pos, tuple(sorted(env2.items())), branch_b),
                    ]
                    full_steps = self._reverse_proof_steps(branch_a, steps_a) + mid_steps + steps_b

                    # Orient larger -> smaller cleanly
                    lhs_raw, rhs_raw = norm_a, norm_b
                    if (rhs_raw.size, str(rhs_raw)) > (lhs_raw.size, str(lhs_raw)):
                        full_steps = self._reverse_proof_steps(lhs_raw, full_steps)
                        lhs_raw, rhs_raw = rhs_raw, lhs_raw

                    lhs_c, rhs_c, steps_c = self._alpha_rename_proof(lhs_raw, rhs_raw, full_steps)
                    if not (set(rhs_c.variables()) <= set(lhs_c.variables())):
                        continue
                    # Keep only compact genuine laws (strictly shrinking OR root-op shift on <= 2 vars)
                    same_root = isinstance(lhs_c, App) and isinstance(rhs_c, App) and lhs_c.op == rhs_c.op
                    if rhs_c.size >= lhs_c.size and (same_root or len(lhs_c.variables()) > 2):
                        continue
                    key = equation_key(lhs_c, rhs_c)
                    if key in known_keys or is_subsumed(lhs_c, rhs_c, rules):
                        continue

                    self._discovery_counter += 1
                    name = f"cp_{self._discovery_counter}"
                    thm = self.kernel.certify(
                        name,
                        lhs_c,
                        rhs_c,
                        steps_c,
                        born_epoch=self.cortex.epoch,
                        origin="critical_pair",
                        register=True,
                    )
                    if verify_unroll:
                        self.kernel.unroll_to_axioms(thm)
                    known_keys.add(key)
                    traj = []
                    c_t = lhs_c
                    for st in steps_c:
                        traj.append((encode_proof_state(c_t, rhs_c), st.rule_name, st.direction))
                        c_t = st.result_term
                    self.cortex.reinforce_trajectory(traj, reward=1.0)
                    self.cortex.record_verified_proof(thm, candidate_for_library=True)
                    discovered.append(thm)
                    rules = rules + [thm]

        return discovered

    def discover_from_axioms(
        self,
        *,
        generations: int = 3,
        max_seed_size: int = 5,
        max_anchor_size: int = 5,
        anchor_expansions: int = 24,
        seed_expansions: int = 65,
        max_seeds_per_gen: int = 36,
        max_discoveries_per_gen: int = 6,
        use_critical_pairs: bool = True,
        verify_unroll: bool = True,
    ) -> List[DiscoveryGenerationReport]:
        """Pure ZERO-GOAL multi-generation Wake-Sleep autonomous mathematical discovery!

        Given ONLY the theory's bare axioms (ZERO target theorems or human hints):
          1. Runs Knuth-Bendix critical-pair unification over active rules to mine structural overlaps.
          2. Size-exhaustively enumerates irreducible signature ASTs (`size 2 -> 3 -> 4 -> ...`)
             and collides them against compact anchor clouds (+ focused E-Graph saturation on tiny
             irreducible terms so deep size-3 root laws like `x ∧ 0 = 0`, `x * 0 = 0`, `x⁻¹ * x = e`
             are discovered BEFORE larger terms!).
          3. Runs `sleep()` with Retroactive Inter-Reduction so newly discovered foundational laws
             automatically dissolve temporary scaffolding and redundant corollaries!
        """
        reports: List[DiscoveryGenerationReport] = []
        all_canonical_seeds = enumerate_signature_terms(
            self.theory, max_size=max_seed_size, max_vars=2, canonical_vars_only=True
        )
        all_anchors_raw = enumerate_signature_terms(
            self.theory, max_size=max_anchor_size, max_vars=2, canonical_vars_only=False
        )
        tiny_targets = [c for c in self.theory.constants] + [Var("x")]

        for gen in range(1, generations + 1):
            t0 = time.perf_counter()
            gen_discovered: List[CertifiedTheorem] = []

            # 0. Knuth-Bendix Critical-Pair Discovery first!
            if use_critical_pairs:
                cp_found = self.discover_critical_pairs(
                    max_new=max(2, max_discoveries_per_gen // 2),
                    verify_unroll=verify_unroll,
                )
                gen_discovered.extend(cp_found)

            rules = self.cortex.active_rules() + [
                t for t in gen_discovered if t.name not in self.cortex.rules
            ]
            known_keys = set(self.cortex._rule_keys.keys()) | {
                equation_key(t.lhs, t.rhs) for t in gen_discovered
            }

            # 1. Filter to irreducible anchors (compact target forms) and build shallow anchor clouds
            anchors = [a for a in all_anchors_raw if not is_reducible_shrinking(a, rules)]
            anchors.sort(key=lambda t: (t.size, len(t.variables()) == 0, str(t)))
            anchors = anchors[:48]

            anchor_clouds: Dict[Term, List[Tuple[Term, Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]]]]] = {}
            for anc in anchors:
                parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {anc: (None, None)}
                pq: List[Tuple[float, int, int, Term]] = [(0.0, 0, 0, anc)]
                tie = 1
                exp = 0
                anchor_clouds.setdefault(anc, []).append((anc, parents))
                while pq and exp < anchor_expansions:
                    _, dep, _, cur = heapq.heappop(pq)
                    exp += 1
                    if dep >= 3:
                        continue
                    for st in generate_rewrites(
                        cur,
                        anc,
                        rules,
                        self.theory,
                        max_term_size=min(15, self.genome.max_term_size),
                        allow_expanding_reverse=(dep < 2),
                    ):
                        nxt = st.result_term
                        if nxt in parents:
                            continue
                        parents[nxt] = (cur, st)
                        anchor_clouds.setdefault(nxt, []).append((anc, parents))
                        prio = 1.6 * (dep + 1) + 0.35 * nxt.size
                        heapq.heappush(pq, (prio, dep + 1, tie, nxt))
                        tie += 1

            # 2. Size-exhaustive seed exploration (smallest irreducible terms strictly first!)
            seeds = [s for s in all_canonical_seeds if s.size >= 2 and not is_reducible_shrinking(s, rules)]
            seeds.sort(key=lambda t: (t.size, len(t.variables()) == 0, str(t)))
            seeds = seeds[:max_seeds_per_gen]

            seeds_explored = 0
            found_at_size: Optional[int] = None

            for seed in seeds:
                if len(gen_discovered) >= max_discoveries_per_gen:
                    break
                # Size-exhaustive discipline: if we found root laws at size <= 3, sleep & inter-reduce
                # BEFORE touching size >= 5 terms so redundant corollaries never form!
                if found_at_size is not None and found_at_size <= 3 and seed.size >= 5:
                    break
                if is_reducible_shrinking(seed, rules):
                    continue
                seeds_explored += 1
                seed_vars = set(seed.variables())

                fwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {seed: (None, None)}
                pq_f: List[Tuple[float, int, int, Term]] = [(0.0, 0, 0, seed)]
                tie_f = 1
                exp_f = 0

                best_hit: Optional[Tuple[int, int, Term, Term, Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]]]] = None

                def _consider_collision(
                    meet_t: Term,
                    anc: Term,
                    bwd_p: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]],
                ) -> None:
                    nonlocal best_hit
                    if anc == seed:
                        return
                    anc_vars = set(anc.variables())
                    if not (anc_vars <= seed_vars):
                        return
                    strict_simp = anc.size < seed.size
                    same_root = (
                        isinstance(seed, App) and isinstance(anc, App) and seed.op == anc.op
                    )
                    structural_push = (
                        anc.size <= seed.size + 1
                        and anc_vars == seed_vars
                        and not same_root
                        and isinstance(seed, App)
                        and isinstance(anc, App)
                    )
                    if not (strict_simp or structural_push):
                        return
                    key = equation_key(seed, anc)
                    if key in known_keys:
                        return
                    if is_subsumed(seed, anc, rules):
                        return
                    rank_key = (0 if strict_simp else 1, anc.size, str(anc))
                    if best_hit is None or rank_key < (0 if best_hit[0] < seed.size else 1, best_hit[0], str(best_hit[2])):
                        best_hit = (anc.size, 0, anc, meet_t, bwd_p)

                while pq_f and exp_f < seed_expansions:
                    _, dep, _, cur = heapq.heappop(pq_f)
                    exp_f += 1
                    if dep >= 4:
                        continue
                    state_vec = encode_proof_state(cur, seed)
                    for st in generate_rewrites(
                        cur,
                        seed,
                        rules,
                        self.theory,
                        max_term_size=min(16, self.genome.max_term_size),
                        allow_expanding_reverse=(dep < 2),
                    ):
                        nxt = st.result_term
                        if nxt in fwd_parents:
                            continue
                        fwd_parents[nxt] = (cur, st)

                        if nxt.size < seed.size and set(nxt.variables()) <= seed_vars:
                            _consider_collision(nxt, nxt, {nxt: (None, None)})

                        if nxt in anchor_clouds:
                            for anc, bwd_p in anchor_clouds[nxt]:
                                _consider_collision(nxt, anc, bwd_p)

                        if best_hit is not None and best_hit[0] == 1:
                            break

                        q_val = self.cortex.score_action(state_vec, st.rule_name, st.direction)
                        prio = 1.55 * (dep + 1) + 0.30 * nxt.size - 0.65 * q_val
                        heapq.heappush(pq_f, (prio, dep + 1, tie_f, nxt))
                        tie_f += 1

                    if best_hit is not None and best_hit[0] == 1:
                        break

                raw_steps: Optional[List[ProofStep]] = None
                target_anc: Optional[Term] = None

                if best_hit is not None:
                    _, _, anc, meet_t, bwd_p = best_hit
                    raw_steps = _reconstruct_bidirectional_proof(seed, anc, meet_t, fwd_parents, bwd_p)
                    target_anc = anc
                elif self.genome.use_egraph and seed.size <= 3:
                    # Deep focus on tiny size <= 3 mysterious expressions (e.g. x ∧ 0, x ∨ 1, x * 0, ¬¬x):
                    # test fast bounded E-Graph against tiny atoms (0, 1, e, x) before ever moving to size >= 4!
                    for atom in tiny_targets:
                        if atom == seed or not (set(atom.variables()) <= seed_vars):
                            continue
                        key_a = equation_key(seed, atom)
                        if key_a in known_keys or is_subsumed(seed, atom, rules):
                            continue
                        eg_steps, _ = egraph_prove(
                            seed,
                            atom,
                            rules,
                            max_iters=4,
                            max_nodes=900,
                            max_term_size=14,
                        )
                        if eg_steps is not None and len(eg_steps) >= 2:
                            raw_steps = eg_steps
                            target_anc = atom
                            break

                if raw_steps is not None and target_anc is not None and len(raw_steps) >= 2:
                    self._discovery_counter += 1
                    name = f"disc_{self._discovery_counter}"
                    thm = self.kernel.certify(
                        name,
                        seed,
                        target_anc,
                        raw_steps,
                        born_epoch=self.cortex.epoch,
                        origin="autonomous_discovery",
                        register=True,
                    )
                    if target_anc.size >= seed.size and thm.primitive_step_count < 3:
                        continue
                    if verify_unroll:
                        self.kernel.unroll_to_axioms(thm)
                    known_keys.add(equation_key(seed, target_anc))
                    traj = []
                    c_term = seed
                    for st in raw_steps:
                        traj.append((encode_proof_state(c_term, target_anc), st.rule_name, st.direction))
                        c_term = st.result_term
                    self.cortex.reinforce_trajectory(traj, reward=1.0)
                    self.cortex.record_verified_proof(thm, candidate_for_library=True)
                    gen_discovered.append(thm)
                    rules = rules + [thm]
                    if found_at_size is None:
                        found_at_size = seed.size

            # 3. Sleep between generations: crystallize lemmas + Retroactive Inter-Reduction!
            s_rep = self.sleep()
            reports.append(
                DiscoveryGenerationReport(
                    generation=gen,
                    seeds_explored=seeds_explored,
                    discovered=gen_discovered,
                    sleep_report=s_rep,
                    elapsed_sec=time.perf_counter() - t0,
                )
            )
            if not gen_discovered:
                break

        return reports

    def sleep(self) -> SleepReport:
        """Run offline sleep consolidation (lemma crystallization, SEQ macro-tactics, active forgetting)."""
        return self.cortex.sleep()

    def train_curriculum(
        self,
        goals: Optional[Sequence[TheoremGoal]] = None,
        *,
        sleep_after_each_tier: bool = True,
        verify_unroll: bool = True,
    ) -> Tuple[List[ProofAttempt], List[SleepReport]]:
        """Run a full wake-sleep continual theorem-proving lifecycle across a tiered ladder."""
        goal_list = list(self.theory.goals if goals is None else goals)
        attempts: List[ProofAttempt] = []
        sleeps: List[SleepReport] = []

        # Group goals sequentially by tier (1 -> 2 -> 3 -> 4), sleeping between tiers!
        tiers = sorted(set(gl.tier for gl in goal_list))
        for tier in tiers:
            tier_goals = [gl for gl in goal_list if gl.tier == tier]
            for gl in tier_goals:
                att = self.prove(gl, learn=True, verify_unroll=verify_unroll)
                attempts.append(att)
                # Sleep cleanly right after solving foundational lemmas so later goals in the same
                # tier (e.g. left_inv using idemp_inv_prod, left_id using left_inv!) can build on them!
                if att.solved and self.genome.use_sleep_lemmas:
                    sleeps.append(self.sleep())
            if sleep_after_each_tier:
                sleeps.append(self.sleep())

        return attempts, sleeps
