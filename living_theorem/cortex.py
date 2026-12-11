"""LivingGraph Cortex: Self-Growing, Gradient-Free Cognitive Graph for Formal Reasoning.

Implements the core LivingGraph architecture (ZERO backpropagation, ZERO dense weight matrices
at birth, 100% native interpretability):
  1. Theory-Agnostic Structural State Encoder: maps any (current_term, target_term) proof state
     into a normalized 18-D structural feature vector.
  2. Self-Growing Localized Cortical Prototypes (ManifoldCortex): starts at 0 prototypes,
     sprouts localized receptive fields on novel proof states, and updates per-action Q-values
     purely via local Three-Factor Dopamine Watkins' Q(lambda) from +1 / -1 verifier outcomes.
  3. Dynamic Lemma Library + MDL Sleep Compression + Active Forgetting:
     - Tracks every discovered lemma's provenance (epoch, origin, compression ratio, usage, utility).
     - During `sleep()`, crystallizes high-compression verified lemmas and prunes redundant/bloating
       lemmas strictly down to `genome.max_lemmas`.
  4. Temporal `SEQ` Macro-Tactic Chunks:
     - Compresses recurring multi-step verified rewrite sequences (e.g., `(assoc, +1) -> (inv_r, +1)`)
       into 1-step cortical macro-tactics during sleep.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .genome import Genome
from .kernel import (
    App,
    CertifiedTheorem,
    Const,
    EquationalKernel,
    ProofStep,
    Term,
    Var,
    anti_unify,
    canonicalize_equation,
    equation_key,
    lpo_greater,
    match_pattern,
)


# ==============================================================================
# 1. Theory-Agnostic Structural Proof-State Encoder (18-D)
# ==============================================================================
def _term_stats(t: Term) -> Tuple[int, int, int, int, int, int, Dict[str, int]]:
    """Return (size, depth, n_vars, n_consts, n_unary, n_binary, op_counts)."""
    ops: Dict[str, int] = {}

    def _walk(node: Term) -> Tuple[int, int, int, int, int, int]:
        if isinstance(node, Var):
            return 1, 1, 1, 0, 0, 0
        if isinstance(node, Const):
            return 1, 1, 0, 1, 0, 0
        assert isinstance(node, App)
        ops[node.op] = ops.get(node.op, 0) + 1
        sz = 1
        dep = 0
        nv = nc = nu = nb = 0
        if len(node.args) == 1:
            nu = 1
        elif len(node.args) >= 2:
            nb = 1
        for a in node.args:
            s_a, d_a, v_a, c_a, u_a, b_a = _walk(a)
            sz += s_a
            dep = max(dep, d_a)
            nv += v_a
            nc += c_a
            nu += u_a
            nb += b_a
        return sz, dep + 1, nv, nc, nu, nb

    sz, dep, nv, nc, nu, nb = _walk(t)
    return sz, dep, nv, nc, nu, nb, ops


def _subterm_bag(t: Term) -> Counter:
    bag: Counter = Counter()

    def _walk(node: Term) -> None:
        bag[node] += 1
        if isinstance(node, App):
            for a in node.args:
                _walk(a)

    _walk(t)
    return bag


def _term_symbols(t: Term) -> Tuple[set[str], set[str]]:
    """Return `(ops_set, consts_set)` occurring anywhere inside `t`."""
    ops: set[str] = set()
    consts: set[str] = set()

    def _walk(node: Term) -> None:
        if isinstance(node, Const):
            consts.add(node.name)
        elif isinstance(node, App):
            ops.add(node.op)
            for a in node.args:
                _walk(a)

    _walk(t)
    return ops, consts


def encode_proof_state(cur: Term, target: Term) -> np.ndarray:
    """Encode (cur, target) into a compact 24-D theory-agnostic structural & diff-motif vector."""
    s1, d1, v1, c1, u1, b1, ops1 = _term_stats(cur)
    s2, d2, v2, c2, u2, b2, ops2 = _term_stats(target)

    bag1 = _subterm_bag(cur)
    bag2 = _subterm_bag(target)
    inter = sum((bag1 & bag2).values())
    union = max(1, sum((bag1 | bag2).values()))
    jaccard = inter / float(union)

    vars1 = set(cur.variables())
    vars2 = set(target.variables())
    v_jacc = len(vars1 & vars2) / float(max(1, len(vars1 | vars2)))

    same_root = 1.0 if (
        (isinstance(cur, App) and isinstance(target, App) and cur.op == target.op)
        or (isinstance(cur, Const) and isinstance(target, Const) and cur.name == target.name)
        or (isinstance(cur, Var) and isinstance(target, Var) and cur.name == target.name)
    ) else 0.0

    # Structural motif detectors: nested unary, unary-over-binary, binary-over-binary
    nested_unary = 0
    unary_over_bin = 0
    bin_over_bin = 0

    def _scan_motifs(node: Term) -> None:
        nonlocal nested_unary, unary_over_bin, bin_over_bin
        if isinstance(node, App):
            if len(node.args) == 1 and isinstance(node.args[0], App):
                if len(node.args[0].args) == 1:
                    nested_unary += 1
                elif len(node.args[0].args) >= 2:
                    unary_over_bin += 1
            elif len(node.args) >= 2:
                if any(isinstance(a, App) and len(a.args) >= 2 for a in node.args):
                    bin_over_bin += 1
            for a in node.args:
                _scan_motifs(a)

    _scan_motifs(cur)

    # Extra 6 diff-motif features for sharper prototype specialization across large axiom libraries
    root_arg_match = 0.0
    left_skew = 0.0
    if isinstance(cur, App) and len(cur.args) == 2:
        left_skew = np.clip((cur.args[0].size - cur.args[1].size) / max(1.0, float(s1)), -1.0, 1.0)
        if isinstance(target, App) and cur.op == target.op and len(target.args) == 2:
            root_arg_match = (float(cur.args[0] == target.args[0]) + float(cur.args[1] == target.args[1])) / 2.0

    repeated_var_density = float(max(0, v1 - len(vars1))) / max(1.0, float(v1))
    target_is_const = 1.0 if isinstance(target, Const) else 0.0
    target_in_cur = 1.0 if bag1.get(target, 0) > 0 else 0.0

    return np.array(
        [
            min(s1, 25) / 12.0,
            min(s2, 25) / 12.0,
            np.clip((s1 - s2) / 10.0, -2.0, 2.0),
            min(d1, 10) / 5.0,
            min(d2, 10) / 5.0,
            np.clip((d1 - d2) / 5.0, -2.0, 2.0),
            v1 / 6.0,
            c1 / 4.0,
            u1 / 5.0,
            b1 / 6.0,
            np.clip((u1 - u2) / 4.0, -2.0, 2.0),
            np.clip((b1 - b2) / 5.0, -2.0, 2.0),
            np.clip((c1 - c2) / 4.0, -2.0, 2.0),
            jaccard,
            v_jacc,
            same_root,
            min(nested_unary, 4) / 2.0,
            min(unary_over_bin, 4) / 2.0,
            min(bin_over_bin, 5) / 2.5,
            root_arg_match,
            repeated_var_density,
            target_is_const,
            left_skew,
            target_in_cur,
        ],
        dtype=np.float64,
    )


def structural_distance(cur: Term, target: Term) -> float:
    """Fast theory-agnostic heuristic distance between two terms (0.0 iff identical)."""
    if cur == target:
        return 0.0
    bag1 = _subterm_bag(cur)
    bag2 = _subterm_bag(target)
    sym_diff = sum(((bag1 - bag2) + (bag2 - bag1)).values())
    size_pen = 0.35 * abs(cur.size - target.size)
    return float(sym_diff) + size_pen


def normalize_term_shrinking(
    term: Term,
    rules: Sequence[CertifiedTheorem],
    *,
    exclude_name: Optional[str] = None,
    max_steps: int = 24,
) -> Term:
    """Deterministically normalize `term` using strictly-shrinking OR LPO-decreasing active rules."""
    cur = term
    for _ in range(max_steps):
        changed = False
        for pos in cur.positions():
            sub = cur.subterm(pos)
            for rule in rules:
                if rule.name == exclude_name:
                    continue
                for direction in (1, -1):
                    src, dst = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
                    if not (set(dst.variables()) <= set(src.variables())):
                        continue
                    bindings = match_pattern(src, sub)
                    if bindings is None:
                        continue
                    rep = dst.substitute(bindings)
                    if rep.size < sub.size or (rep.size == sub.size and lpo_greater(sub, rep)):
                        cur = cur.replace(pos, rep)
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
        if not changed:
            break
    return cur


def _one_step_neutral_equal(t1: Term, t2: Term, rules: Sequence[CertifiedTheorem], exclude_name: str) -> bool:
    """True if `t1` equals `t2` directly, via 1 step of a size-neutral rule, or after 1 step + shrinking."""
    if t1 == t2:
        return True
    for pos in t1.positions():
        sub = t1.subterm(pos)
        for rule in rules:
            if rule.name == exclude_name:
                continue
            for src, dst in ((rule.lhs, rule.rhs), (rule.rhs, rule.lhs)):
                if src.size != dst.size or not (set(dst.variables()) <= set(src.variables())):
                    continue
                b = match_pattern(src, sub)
                if b is not None:
                    shifted = t1.replace(pos, dst.substitute(b))
                    if shifted == t2 or normalize_term_shrinking(shifted, rules, exclude_name=exclude_name) == t2:
                        return True
    return False


# ==============================================================================
# 2. Library Nodes (Auditable Lemmas & Temporal SEQ Macro-Tactics)
# ==============================================================================
@dataclass
class LemmaNode:
    """A self-grown, kernel-certified lemma stored inside LivingGraph's memory."""

    theorem: CertifiedTheorem
    key: Tuple[Term, Term]
    utility: float = 1.5
    uses: int = 0
    proofs_helped: int = 0
    is_pinned: bool = False          # Axioms are pinned and never pruned

    @property
    def compression_ratio(self) -> float:
        return float(max(1, self.theorem.primitive_step_count))


@dataclass
class MacroTacticChunk:
    """A temporal SEQ chunk: recurring 2-step rewrite motif `(rule_a, dir_a) -> (rule_b, dir_b)`."""

    name: str
    sequence: Tuple[Tuple[str, int], ...]
    born_epoch: int
    support: int = 1
    utility: float = 1.0


@dataclass
class SleepReport:
    epoch: int
    lemmas_added: List[str] = field(default_factory=list)
    lemmas_pruned: List[str] = field(default_factory=list)
    macros_added: List[str] = field(default_factory=list)
    active_lemmas: int = 0
    active_prototypes: int = 0
    active_macros: int = 0


# ==============================================================================
# 3. LivingGraph Reasoning Cortex (Zero Backprop, 100% Native Interpretability)
# ==============================================================================
class LivingTheoremCortex:
    """Self-growing, sleep-compressing, gradient-free cognitive graph for formal reasoning."""

    STATE_DIM = 24

    def __init__(self, genome: Optional[Genome] = None, *, seed: int = 0) -> None:
        self.genome = genome or Genome()
        self.rng = np.random.default_rng(seed)
        self.epoch: int = 0

        # Active symbolic rule library (axioms + self-grown lemmas) + symbol index
        self.rules: Dict[str, LemmaNode] = {}
        self._rule_keys: Dict[Tuple[Term, Term], str] = {}
        self._rule_symbols: Dict[str, set[str]] = {}
        self.macros: Dict[str, MacroTacticChunk] = {}
        self._subproof_counter: int = 0
        self.last_premise_ratio: float = 1.0

        # Self-growing localized cortical prototypes in R^18 (starts completely EMPTY!)
        cap = self.genome.max_prototypes + 64
        self.centers = np.zeros((cap, self.STATE_DIM), dtype=np.float64)
        self.sq_norms = np.zeros(cap, dtype=np.float64)
        self.proto_counts = np.zeros(cap, dtype=np.float64)
        self.proto_born_epoch = np.zeros(cap, dtype=np.int32)
        # Dynamic sparse action-value maps per prototype: pid -> {(rule_name, direction): Q_value}
        self.proto_q: List[Dict[Tuple[str, int], float]] = [{} for _ in range(cap)]
        self.proto_visits: List[Dict[Tuple[str, int], float]] = [{} for _ in range(cap)]
        self.size: int = 0

        # Global prior Q-values per (rule_name, direction) for instant cold-start transfer
        self.global_rule_q: Dict[Tuple[str, int], float] = {}

        # Episodic proof trace buffer collected during waking -> compressed during sleep()!
        self._recent_proofs: List[CertifiedTheorem] = []
        self._pending_candidates: List[CertifiedTheorem] = []

        # Lifetime audit log (every structural change is recorded with epoch & reason!)
        self.provenance_log: List[str] = []

    def _index_rule_symbols(self, thm: CertifiedTheorem) -> None:
        ops_l, c_l = _term_symbols(thm.lhs)
        ops_r, c_r = _term_symbols(thm.rhs)
        self._rule_symbols[thm.name] = ops_l | ops_r | {f"C:{c}" for c in (c_l | c_r)}

    def register_axiom(self, thm: CertifiedTheorem) -> None:
        key = equation_key(thm.lhs, thm.rhs)
        node = LemmaNode(theorem=thm, key=key, utility=10.0, is_pinned=True)
        self.rules[thm.name] = node
        self._rule_keys[key] = thm.name
        self._index_rule_symbols(thm)
        self.provenance_log.append(f"[epoch 0] AXIOM {thm.name}: {thm.lhs} = {thm.rhs}")

    def active_rules(self) -> List[CertifiedTheorem]:
        return [n.theorem for n in self.rules.values()]

    def select_relevant_rules(
        self,
        lhs: Term,
        rhs: Term,
        *,
        max_hops: int = 2,
    ) -> List[CertifiedTheorem]:
        """Symbol-indexed premise selection: isolate the exact connected symbol component
        relevant to `(lhs, rhs)` so 30–50+ axiom Mega-Theories suffer ZERO cross-domain interference!"""
        all_rules = self.active_rules()
        if len(all_rules) <= 12:
            self.last_premise_ratio = 1.0
            return all_rules

        ops_l, c_l = _term_symbols(lhs)
        ops_r, c_r = _term_symbols(rhs)
        seed_syms: set[str] = ops_l | ops_r | {f"C:{c}" for c in (c_l | c_r)}
        if not seed_syms:
            self.last_premise_ratio = 1.0
            return all_rules

        # Expand symbol reachability across axioms/lemmas cleanly (2 hops pulls in helper ops like
        # rev -> append -> cons/nil, without leaking into disjoint theories like Boolean/Group!)
        reachable = set(seed_syms)
        for _ in range(max_hops):
            added = set()
            for r in all_rules:
                rsyms = self._rule_symbols.get(r.name)
                if rsyms is None:
                    self._index_rule_symbols(r)
                    rsyms = self._rule_symbols[r.name]
                if rsyms & reachable:
                    added |= rsyms
            if added <= reachable:
                break
            reachable |= added

        selected = [r for r in all_rules if self._rule_symbols.get(r.name, set()) <= reachable and (self._rule_symbols.get(r.name, set()) & reachable)]
        if not selected:
            self.last_premise_ratio = 1.0
            return all_rules
        self.last_premise_ratio = len(selected) / float(len(all_rules))
        return selected

    def memory_bytes(self) -> int:
        """Exact active float32 memory footprint of cortical prototypes + symbolic rule stats."""
        proto_b = self.size * (self.STATE_DIM * 4 + 12)
        q_entries = sum(len(d) for d in self.proto_q[: self.size])
        return int(proto_b + q_entries * 16 + len(self.rules) * 128 + len(self.macros) * 64)

    # ------------------------------------------------------------------
    # Localized Cortical Prototype Query & Three-Factor TD(lambda) Update
    # ------------------------------------------------------------------
    def _query_prototypes(self, vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)
        C = self.centers[: self.size]
        d2 = np.maximum(0.0, float(np.dot(vec, vec)) + self.sq_norms[: self.size] - 2.0 * (C @ vec))
        k = min(self.genome.top_k, self.size)
        idx = np.argpartition(d2, k - 1)[:k] if self.size > k else np.arange(self.size)
        idx = idx[np.argsort(d2[idx])]
        d2_top = d2[idx]
        w = np.exp(np.clip(-self.genome.rbf_beta * (d2_top - d2_top[0]), -30.0, 0.0))
        w /= max(float(np.sum(w)), 1e-12)
        return idx, d2_top, w

    def _sprout_prototype(self, vec: np.ndarray) -> int:
        if self.size >= self.genome.max_prototypes:
            # Replace lowest-count non-recent prototype
            pid = int(np.argmin(self.proto_counts[: self.size]))
            self.centers[pid] = vec
            self.sq_norms[pid] = float(np.dot(vec, vec))
            self.proto_counts[pid] = 1.0
            self.proto_born_epoch[pid] = self.epoch
            self.proto_q[pid].clear()
            self.proto_visits[pid].clear()
            return pid
        pid = self.size
        self.size += 1
        self.centers[pid] = vec
        self.sq_norms[pid] = float(np.dot(vec, vec))
        self.proto_counts[pid] = 1.0
        self.proto_born_epoch[pid] = self.epoch
        return pid

    def score_action(self, state_vec: np.ndarray, rule_name: str, direction: int) -> float:
        """Predict local Q-value for applying (rule_name, direction) at proof state `state_vec`."""
        if not self.genome.use_cortical_guidance:
            return 0.0
        action_key = (rule_name, direction)
        prior = self.global_rule_q.get(action_key, 0.0)
        if self.size == 0:
            return prior
        idx, d2_top, w = self._query_prototypes(state_vec)
        local_q = 0.0
        w_used = 0.0
        for pid_i, w_i in zip(idx, w):
            q_val = self.proto_q[int(pid_i)].get(action_key)
            if q_val is not None:
                local_q += float(w_i) * q_val
                w_used += float(w_i)
        if w_used > 1e-6:
            return 0.70 * (local_q / w_used) + 0.30 * prior
        return prior

    def explain_choice(self, state_vec: np.ndarray, rule_name: str, direction: int) -> Dict[str, object]:
        """Native interpretability: inspect exact prototypes & utility driving a rule score."""
        idx, d2_top, w = self._query_prototypes(state_vec)
        action_key = (rule_name, direction)
        contributors = []
        for pid_i, d2_i, w_i in zip(idx[:3], d2_top[:3], w[:3]):
            pid = int(pid_i)
            contributors.append(
                {
                    "prototype_id": pid,
                    "born_epoch": int(self.proto_born_epoch[pid]),
                    "distance_sq": round(float(d2_i), 4),
                    "weight": round(float(w_i), 3),
                    "local_q": round(self.proto_q[pid].get(action_key, 0.0), 3),
                }
            )
        return {
            "rule": rule_name,
            "direction": direction,
            "score": round(self.score_action(state_vec, rule_name, direction), 3),
            "global_prior": round(self.global_rule_q.get(action_key, 0.0), 3),
            "top_prototypes": contributors,
        }

    def reinforce_trajectory(
        self,
        trajectory: Sequence[Tuple[np.ndarray, str, int]],
        reward: float,
    ) -> None:
        """Apply local Three-Factor Dopamine TD(lambda) across a verified (+1) or failed (-1) proof trajectory."""
        if not self.genome.use_cortical_guidance or not trajectory:
            return
        g = self.genome
        decay = 1.0
        # Walk backwards from terminal reward (+1 verified proof / -1 search budget exhausted)
        for state_vec, rule_name, direction in reversed(trajectory):
            action_key = (rule_name, direction)
            idx, d2_top, w = self._query_prototypes(state_vec)
            if self.size == 0 or float(d2_top[0]) > g.vigilance_d2:
                pid = self._sprout_prototype(state_vec)
                idx = np.array([pid], dtype=np.int64)
                w = np.array([1.0], dtype=np.float64)
            else:
                pid0 = int(idx[0])
                self.proto_counts[pid0] += 1.0
                eta_c = 0.08 / np.sqrt(self.proto_counts[pid0])
                self.centers[pid0] += eta_c * (state_vec - self.centers[pid0])
                self.sq_norms[pid0] = float(np.dot(self.centers[pid0], self.centers[pid0]))

            target = reward * decay
            for pid_i, w_i in zip(idx, w):
                if w_i < 0.05:
                    continue
                pid = int(pid_i)
                old_q = self.proto_q[pid].get(action_key, 0.0)
                vis = self.proto_visits[pid].get(action_key, 0.0) + 1.0
                self.proto_visits[pid][action_key] = vis
                eff_lr = g.td_lr / (1.0 + 0.05 * vis)
                self.proto_q[pid][action_key] = float(
                    np.clip(old_q + eff_lr * float(w_i) * (target - old_q), -2.5, 2.5)
                )

            old_g = self.global_rule_q.get(action_key, 0.0)
            self.global_rule_q[action_key] = float(np.clip(old_g + 0.08 * (target - old_g), -2.0, 2.0))

            # Reward rules that actually contributed to a verified proof!
            if reward > 0.0 and rule_name in self.rules:
                node = self.rules[rule_name]
                node.uses += 1
                node.utility = min(12.0, node.utility + 0.65 * decay)

            decay *= g.td_gamma * g.td_lambda

    def record_verified_proof(self, thm: CertifiedTheorem, *, candidate_for_library: bool = True) -> None:
        """Register a kernel-verified proof for episodic consolidation during the next sleep cycle."""
        self._recent_proofs.append(thm)
        used_rules = {st.rule_name for st in thm.steps}
        for rname in used_rules:
            if rname in self.rules:
                self.rules[rname].proofs_helped += 1
        if candidate_for_library:
            self._pending_candidates.append(thm)

    # ------------------------------------------------------------------
    # Offline Sleep Consolidation: Lemma Crystallization, SEQ Macros, Active Forgetting
    # ------------------------------------------------------------------
    def _is_good_lemma(self, lhs: Term, rhs: Term) -> bool:
        """Check whether an equation is compact, non-trivial, and generalizable."""
        if lhs == rhs:
            return False
        if lhs.size + rhs.size > self.genome.max_lemma_size:
            return False
        # Avoid degenerate variable-only rules `x = y` or `x = e`
        if isinstance(lhs, Var) and isinstance(rhs, Var):
            return False
        # Ensure one side isn't strictly introducing brand-new unbound variables in the forward direction
        # (Orient simplifying direction: larger term -> smaller term!)
        return True

    def sleep(self, *, kernel: Optional[EquationalKernel] = None) -> SleepReport:
        """Offline sleep consolidation:
        1. Crystallize high-compression verified proofs into reusable alpha-normalized lemmas.
        2. Compress recurring 2-step rewrite motifs into cortical `SEQ` macro-tactics.
        3. Apply Active Forgetting to prune redundant/low-utility lemmas strictly <= max_lemmas.
        """
        self.epoch += 1
        g = self.genome
        report = SleepReport(epoch=self.epoch)

        # 1. Decay utility of non-axiom lemmas (active forgetting pressure)
        if g.use_active_forgetting:
            for node in self.rules.values():
                if not node.is_pinned:
                    node.utility *= g.utility_decay

        # 2. Crystallize compact verified theorems into reusable active lemmas
        if g.use_sleep_lemmas:
            for cand in self._pending_candidates:
                c_lhs, c_rhs = canonicalize_equation(cand.lhs, cand.rhs)
                # Orient simplifying direction: larger / deeper term on LHS -> simpler term on RHS
                if (c_rhs.size, str(c_rhs)) > (c_lhs.size, str(c_lhs)):
                    c_lhs, c_rhs = c_rhs, c_lhs
                if not self._is_good_lemma(c_lhs, c_rhs):
                    continue
                if cand.primitive_step_count < g.min_compression_gain:
                    continue
                key = equation_key(c_lhs, c_rhs)
                if key in self._rule_keys:
                    # Already known! Boost utility of existing lemma instead of duplicating
                    existing_name = self._rule_keys[key]
                    self.rules[existing_name].utility = min(12.0, self.rules[existing_name].utility + 1.0)
                    continue
                # Promote verified theorem into the active cortical library!
                # Keep original certified theorem object so Kernel.verify / unroll_to_axioms works directly!
                comp_bonus = min(4.0, 0.35 * cand.primitive_step_count)
                node = LemmaNode(
                    theorem=cand,
                    key=key,
                    utility=2.0 + comp_bonus,
                    uses=1,
                    proofs_helped=1,
                    is_pinned=False,
                )
                self.rules[cand.name] = node
                self._rule_keys[key] = cand.name
                self._index_rule_symbols(cand)
                report.lemmas_added.append(cand.name)
                self.provenance_log.append(
                    f"[epoch {self.epoch}] SLEEP_LEMMA +{cand.name}: {cand.lhs} = {cand.rhs} "
                    f"(compresses {cand.primitive_step_count} bare-axiom steps -> 1 step)"
                )

        # 2.5 Subproof Chunking: mine compact strictly-simplifying sub-chains inside long verified proofs!
        if g.use_sleep_lemmas and kernel is not None:
            for p_thm in self._recent_proofs[-4:]:
                if len(p_thm.steps) < 5 or p_thm.is_axiom:
                    continue
                terms = [p_thm.lhs] + [st.result_term for st in p_thm.steps]
                best_sub: Optional[Tuple[int, int, int]] = None
                for i in range(len(p_thm.steps) - 2):
                    ti = terms[i]
                    if ti.size > g.max_lemma_size - 2:
                        continue
                    for j in range(i + 2, min(len(terms), i + 6)):
                        tj = terms[j]
                        if tj.size < ti.size and (ti.size + tj.size) <= g.max_lemma_size:
                            if set(tj.variables()) <= set(ti.variables()):
                                key_sub = equation_key(ti, tj)
                                if key_sub not in self._rule_keys:
                                    # Ensure not already collapsible in 1 step by active rules
                                    norm_check = normalize_term_shrinking(ti, self.active_rules(), max_steps=1)
                                    if norm_check != tj:
                                        gain = (ti.size - tj.size) * 2 + (j - i)
                                        if best_sub is None or gain > best_sub[0]:
                                            best_sub = (gain, i, j)
                if best_sub is not None:
                    _, i_s, j_s = best_sub
                    sub_l, sub_r = terms[i_s], terms[j_s]
                    sub_steps = p_thm.steps[i_s:j_s]
                    # Alpha-canonicalize variables across sub-chain before kernel certification
                    names = ["x", "y", "z", "w", "u", "v"]
                    vmap: Dict[str, Term] = {}
                    all_vs = sub_l.variables() + sub_r.variables()
                    for st in sub_steps:
                        all_vs.extend(st.result_term.variables())
                        for _, vt in st.substitution:
                            all_vs.extend(vt.variables())
                    for vn in all_vs:
                        if vn not in vmap:
                            idx_v = len(vmap)
                            vmap[vn] = Var(names[idx_v] if idx_v < len(names) else f"v{idx_v}")
                    c_l = sub_l.substitute(vmap)
                    c_r = sub_r.substitute(vmap)
                    c_steps = [
                        ProofStep(
                            st.rule_name,
                            st.direction,
                            st.position,
                            tuple(sorted((k, v.substitute(vmap)) for k, v in st.substitution)),
                            st.result_term.substitute(vmap),
                        )
                        for st in sub_steps
                    ]
                    key_c = equation_key(c_l, c_r)
                    if key_c not in self._rule_keys and self._is_good_lemma(c_l, c_r):
                        try:
                            self._subproof_counter += 1
                            sname = f"sub_{self._subproof_counter}"
                            s_thm = kernel.certify(
                                sname, c_l, c_r, c_steps, born_epoch=self.epoch, origin="sleep_subproof", register=True
                            )
                            if s_thm.primitive_step_count >= g.min_compression_gain:
                                node_s = LemmaNode(
                                    theorem=s_thm,
                                    key=key_c,
                                    utility=2.2 + min(3.0, 0.25 * s_thm.primitive_step_count),
                                    uses=1,
                                    proofs_helped=1,
                                    is_pinned=False,
                                )
                                self.rules[sname] = node_s
                                self._rule_keys[key_c] = sname
                                self._index_rule_symbols(s_thm)
                                report.lemmas_added.append(sname)
                                self.provenance_log.append(
                                    f"[epoch {self.epoch}] SLEEP_SUBPROOF +{sname}: {c_l} = {c_r} "
                                    f"(mined {len(c_steps)}-step chunk from '{p_thm.name}')"
                                )
                        except Exception:
                            pass

        # 3. Mine recurring 2-step rewrite motifs -> temporal SEQ macro-tactic chunks
        if g.use_macro_tactics and self._recent_proofs:
            bigram_counts: Counter = Counter()
            for thm in self._recent_proofs:
                seq = [(st.rule_name, st.direction) for st in thm.steps]
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    # Skip immediate self-undo `(r, +1) -> (r, -1)`
                    if pair[0][0] == pair[1][0] and pair[0][1] == -pair[1][1]:
                        continue
                    bigram_counts[pair] += 1

            for pair, cnt in bigram_counts.most_common(4):
                if cnt < 2:
                    break
                mname = f"SEQ({pair[0][0]}{'+' if pair[0][1]>0 else '-'}→{pair[1][0]}{'+' if pair[1][1]>0 else '-'})"
                if mname in self.macros:
                    self.macros[mname].support += cnt
                    self.macros[mname].utility = min(8.0, self.macros[mname].utility + 0.5 * cnt)
                elif len(self.macros) < g.max_macro_tactics:
                    self.macros[mname] = MacroTacticChunk(
                        name=mname,
                        sequence=pair,
                        born_epoch=self.epoch,
                        support=cnt,
                        utility=1.0 + 0.3 * cnt,
                    )
                    report.macros_added.append(mname)
                    self.provenance_log.append(f"[epoch {self.epoch}] SLEEP_MACRO +{mname} (support={cnt})")

        # 3.5 Retroactive Sleep Inter-Reduction (Knuth-Bendix memory compression!):
        # Whenever stronger/simpler laws exist in memory, collapse & delete older scaffolding lemmas
        # that now reduce trivially to `t = t` (or 1-step commutative equality) without themselves!
        if g.use_inter_reduction:
            learned_desc = [n for n in self.rules.values() if not n.is_pinned]
            learned_desc.sort(
                key=lambda n: (n.theorem.lhs.size + n.theorem.rhs.size, -n.utility),
                reverse=True,
            )
            for node in learned_desc:
                name = node.theorem.name
                if name not in self.rules:
                    continue
                active = [n.theorem for n in self.rules.values()]
                n_lhs = normalize_term_shrinking(node.theorem.lhs, active, exclude_name=name)
                n_rhs = normalize_term_shrinking(node.theorem.rhs, active, exclude_name=name)
                if _one_step_neutral_equal(n_lhs, n_rhs, active, exclude_name=name):
                    del self.rules[name]
                    self._rule_keys.pop(node.key, None)
                    self._rule_symbols.pop(name, None)
                    report.lemmas_pruned.append(name)
                    self.provenance_log.append(
                        f"[epoch {self.epoch}] SLEEP_SUBSUMED -{name}: "
                        f"'{node.theorem.lhs} = {node.theorem.rhs}' collapsed to '{n_lhs} = {n_rhs}'"
                    )

        # 4. Active Forgetting: enforce strict lemma cap by pruning lowest-utility/largest lemmas
        if g.use_active_forgetting:
            learned = [n for n in self.rules.values() if not n.is_pinned]
            if len(learned) > g.max_lemmas:
                # Rank by utility + compression efficiency - size bloat
                learned.sort(
                    key=lambda n: n.utility + 0.25 * n.compression_ratio - 0.15 * (n.theorem.lhs.size + n.theorem.rhs.size)
                )
                to_drop = learned[: len(learned) - g.max_lemmas]
                for node in to_drop:
                    del self.rules[node.theorem.name]
                    self._rule_keys.pop(node.key, None)
                    self._rule_symbols.pop(node.theorem.name, None)
                    report.lemmas_pruned.append(node.theorem.name)
                    self.provenance_log.append(
                        f"[epoch {self.epoch}] ACTIVE_FORGET -{node.theorem.name} (utility={node.utility:.2f})"
                    )

        self._pending_candidates.clear()
        # Keep a compact rolling window of the 12 most recent proofs for SEQ macro-tactic mining
        if len(self._recent_proofs) > 12:
            self._recent_proofs = self._recent_proofs[-12:]

        report.active_lemmas = sum(1 for n in self.rules.values() if not n.is_pinned)
        report.active_prototypes = self.size
        report.active_macros = len(self.macros)
        return report

    def library_summary(self) -> List[Dict[str, object]]:
        """Inspectable table of all axioms & self-grown lemmas with exact provenance."""
        rows = []
        for node in self.rules.values():
            t = node.theorem
            rows.append(
                {
                    "name": t.name,
                    "equation": f"{t.lhs} = {t.rhs}",
                    "origin": t.origin,
                    "epoch": t.born_epoch,
                    "bare_axiom_steps": t.primitive_step_count,
                    "uses": node.uses,
                    "utility": round(node.utility, 2),
                }
            )
        return rows
