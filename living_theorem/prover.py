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
    # Include unary wraps (e.g., inv(x)) of compact variables/subterms
    base_items = list(pool)
    for op in theory.unary_ops:
        for t in base_items:
            if t.size <= 3:
                _add(App(op, (t,)))
    # Keep deterministic compact order (prefer smaller terms first, plus exact `cur` & `target`)
    pool.sort(key=lambda t: (t.size, str(t)))
    return pool[:14]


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
        for direction in (1, -1):
            src_pat, dst_pat = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
            src_vars = set(src_pat.variables())
            dst_vars = set(dst_pat.variables())
            free_vars = sorted(dst_vars - src_vars)

            # Restrict strongly expanding variable-introducing rewrites to concise positions
            if free_vars and not allow_expanding_reverse:
                continue
            if len(free_vars) > 2:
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
                        # instantiate using compact variable pairs present in (cur, target)!
                        var_cands = [t for t in inst_pool if isinstance(t, Var) or t.size <= 2][:5]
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
            rewrites = generate_rewrites(
                cur,
                target,
                rules,
                self.theory,
                max_term_size=g.max_term_size,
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
                lemma_bonus = 0.0 if (rnode is None or rnode.is_pinned) else min(1.5, 0.28 * np.log1p(rnode.compression_ratio))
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
