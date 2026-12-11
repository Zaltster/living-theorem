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
            # (e.g. 0 -> x*0, 1 -> x|1, x -> x|(x&y), x -> K x y) where an unbound variable appears only once.
            # Conserved cancellation/bridge rules (e.g. 0 -> x+(-x), y -> (-x)+(x+y), 1 -> x|~x) have count >= 2!
            if free_vars and any(_count_var(dst_pat, fv) < 2 for fv in free_vars):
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
                        for cand in inst_pool:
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
        self.kernel = EquationalKernel(theory.axioms)
        self.cortex = LivingTheoremCortex(self.genome, seed=seed)
        for ax in self.kernel.axioms:
            self.cortex.register_axiom(ax)
        self.proven_theorems: Dict[str, CertifiedTheorem] = {}
        self._discovery_counter: int = 0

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
        """Attempt to prove `goal.lhs = goal.rhs` via cortical-guided bidirectional search."""
        t0 = time.perf_counter()
        g = self.genome
        budget = g.max_search_steps if max_expansions is None else max_expansions
        rules = self.cortex.active_rules()
        scorer = custom_scorer if custom_scorer is not None else self.cortex.score_action

        if goal.lhs == goal.rhs:
            thm = self.kernel.certify(goal.name, goal.lhs, goal.rhs, (), born_epoch=self.cortex.epoch, origin="goal_proof")
            return ProofAttempt(goal.name, True, thm, 0, time.perf_counter() - t0, 0, 0, True)

        # Bidirectional priority frontiers: (priority, depth, tie_breaker, term, last_action)
        fwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {goal.lhs: (None, None)}
        bwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {goal.rhs: (None, None)}
        fwd_depth: Dict[Term, int] = {goal.lhs: 0}
        bwd_depth: Dict[Term, int] = {goal.rhs: 0}

        tie = 0
        fwd_pq: List[Tuple[float, int, int, Term, Optional[Tuple[str, int]]]] = [
            (structural_distance(goal.lhs, goal.rhs), 0, tie, goal.lhs, None)
        ]
        tie += 1
        bwd_pq: List[Tuple[float, int, int, Term, Optional[Tuple[str, int]]]] = [
            (structural_distance(goal.rhs, goal.lhs), 0, tie, goal.rhs, None)
        ]
        tie += 1

        expansions = 0
        meet_term: Optional[Term] = None
        best_failed_fwd: Optional[Term] = None
        best_failed_dist = 1e9

        while expansions < budget and (fwd_pq or bwd_pq):
            # Alternate cleanly between forward and backward frontiers (balanced meet-in-the-middle!)
            expand_fwd = bool(fwd_pq) and (not bwd_pq or len(fwd_parents) <= len(bwd_parents))
            pq = fwd_pq if expand_fwd else bwd_pq
            own_parents = fwd_parents if expand_fwd else bwd_parents
            own_depth = fwd_depth if expand_fwd else bwd_depth
            other_parents = bwd_parents if expand_fwd else fwd_parents
            target = goal.rhs if expand_fwd else goal.lhs

            _, depth, _, cur, last_act = heapq.heappop(pq)
            expansions += 1

            state_vec = encode_proof_state(cur, target)
            effective_max_size = max(g.max_term_size, goal.lhs.size + 8, goal.rhs.size + 8)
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

                # Priority: lower is explored sooner!
                # Combines structural heuristic + depth + LivingGraph cortical Q-value + SEQ macro bonus
                # + mild lemma compression bonus (prefer high-level learned lemmas!).
                q_val = scorer(state_vec, st.rule_name, st.direction)
                m_bonus = self._macro_bonus(last_act, (st.rule_name, st.direction))
                rnode = self.cortex.rules.get(st.rule_name)
                if rnode is None or rnode.is_pinned or nxt.size > cur.size:
                    lemma_bonus = 0.0
                else:
                    lemma_bonus = min(1.5, 0.28 * np.log1p(rnode.compression_ratio))
                # Gentle simplification bonus (curiosity toward simpler expressions!)
                simp_bonus = g.curiosity_weight * max(-1.0, min(2.0, (cur.size - nxt.size) * 0.45))
                prio = 0.65 * dist + 1.85 * (depth + 1) - 1.10 * q_val - m_bonus - lemma_bonus - simp_bonus

                heapq.heappush(pq, (prio, depth + 1, tie, nxt, (st.rule_name, st.direction)))
                tie += 1

            if meet_term is not None:
                break

        if meet_term is not None:
            raw_steps = _reconstruct_bidirectional_proof(
                goal.lhs, goal.rhs, meet_term, fwd_parents, bwd_parents
            )
            thm = self.kernel.certify(
                goal.name,
                goal.lhs,
                goal.rhs,
                raw_steps,
                born_epoch=self.cortex.epoch,
                origin="goal_proof",
                register=True,
            )
            unroll_ok = False
            bare_steps = thm.primitive_step_count
            if verify_unroll:
                unrolled = self.kernel.unroll_to_axioms(thm)
                bare_steps = len(unrolled)
                unroll_ok = True

            self.proven_theorems[goal.name] = thm

            if learn:
                # Reinforce exact verified proof trajectory with +1.0 dopamine reward!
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
        verify_unroll: bool = True,
    ) -> List[DiscoveryGenerationReport]:
        """Pure ZERO-GOAL multi-generation Wake-Sleep autonomous mathematical discovery!

        Given ONLY the theory's bare axioms (ZERO target theorems or human hints):
          1. Mechanically enumerates compact signature ASTs and keeps only irreducible (mysterious) terms.
          2. Builds lightweight equational clouds around compact irreducible anchors.
          3. Explores outward from irreducible seeds via cortical-guided search; whenever two distinct
             irreducible clouds collide, reconstructs an exact bidirectional proof, verifies logical
             novelty (`not is_subsumed`), certifies + unrolls down to bare axioms, reinforces the
             cortex with +1.0 dopamine, and crystallizes the theorem during `sleep()`.
          4. Repeats across multiple wake-sleep generations so deep laws emerge atop self-discovered lemmas!
        """
        reports: List[DiscoveryGenerationReport] = []
        all_canonical_seeds = enumerate_signature_terms(
            self.theory, max_size=max_seed_size, max_vars=2, canonical_vars_only=True
        )
        all_anchors_raw = enumerate_signature_terms(
            self.theory, max_size=max_anchor_size, max_vars=2, canonical_vars_only=False
        )

        for gen in range(1, generations + 1):
            t0 = time.perf_counter()
            rules = self.cortex.active_rules()
            known_keys = set(self.cortex._rule_keys.keys())

            # 1. Filter to irreducible anchors (compact target forms) and build shallow anchor clouds
            anchors = [a for a in all_anchors_raw if not is_reducible_shrinking(a, rules)]
            # Keep smallest, most general anchors first (cap to stay blazing fast!)
            anchors.sort(key=lambda t: (t.size, len(t.variables()) == 0, str(t)))
            anchors = anchors[:48]

            # Map reached_term -> list of (anchor_term, bwd_parents_dict_for_anchor)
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

            # 2. Explore outward from compact irreducible seeds (size >= 2) looking for novel collisions!
            seeds = [s for s in all_canonical_seeds if s.size >= 2 and not is_reducible_shrinking(s, rules)]
            seeds.sort(key=lambda t: (t.size, len(t.variables()) == 0, str(t)))
            seeds = seeds[:max_seeds_per_gen]

            gen_discovered: List[CertifiedTheorem] = []
            seeds_explored = 0

            for seed in seeds:
                if len(gen_discovered) >= max_discoveries_per_gen:
                    break
                # Re-check irreducibility against rules discovered earlier in this same generation
                if is_reducible_shrinking(seed, rules):
                    continue
                seeds_explored += 1
                seed_vars = set(seed.variables())

                fwd_parents: Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]] = {seed: (None, None)}
                pq_f: List[Tuple[float, int, int, Term]] = [(0.0, 0, 0, seed)]
                tie_f = 1
                exp_f = 0

                best_hit: Optional[Tuple[int, int, Term, Term, Dict[Term, Tuple[Optional[Term], Optional[ProofStep]]]]] = None
                # best_hit = (target_size, neg_prim_est, target_anchor, meet_term, bwd_parents)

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
                    # Accept either strict simplification (anc.size < seed.size) OR
                    # structural pushing across distinct root ops (e.g. (x*y)^-1 = y^-1 * x^-1, ~(x|y) = ~x & ~y)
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
                    # Prefer strictly simpler targets first, then smallest size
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

                        # Direct strict simplification without even needing an anchor cloud
                        if nxt.size < seed.size and set(nxt.variables()) <= seed_vars:
                            _consider_collision(nxt, nxt, {nxt: (None, None)})

                        # Meet-in-the-middle collision with any compact anchor cloud!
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

                if best_hit is not None:
                    _, _, anc, meet_t, bwd_p = best_hit
                    raw_steps = _reconstruct_bidirectional_proof(seed, anc, meet_t, fwd_parents, bwd_p)
                    if len(raw_steps) < 2:
                        continue
                    # Reject trivial equal-size root-push unless it truly saves >= 3 bare-axiom steps
                    self._discovery_counter += 1
                    name = f"disc_{self._discovery_counter}"
                    thm = self.kernel.certify(
                        name,
                        seed,
                        anc,
                        raw_steps,
                        born_epoch=self.cortex.epoch,
                        origin="autonomous_discovery",
                        register=True,
                    )
                    if anc.size >= seed.size and thm.primitive_step_count < 3:
                        continue
                    if verify_unroll:
                        self.kernel.unroll_to_axioms(thm)
                    known_keys.add(equation_key(seed, anc))
                    # Reinforce cortical prototypes from the self-discovered proof!
                    traj: List[Tuple[np.ndarray, str, int]] = []
                    c_term = seed
                    for st in raw_steps:
                        traj.append((encode_proof_state(c_term, anc), st.rule_name, st.direction))
                        c_term = st.result_term
                    self.cortex.reinforce_trajectory(traj, reward=1.0)
                    self.cortex.record_verified_proof(thm, candidate_for_library=True)
                    gen_discovered.append(thm)
                    # Add to local list so later seeds in the same generation don't rediscover trivial corollaries
                    rules = rules + [thm]

            # 3. Sleep between generations to crystallize self-discovered lemmas & SEQ macros!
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
