"""Proof-Producing E-Graph (Equality Saturation) with Cortical Rule Scheduling.

Implements Nieuwenhuis–Oliveras (2005) timestamped proof-producing congruence closure:
  - Equivalent subterms (e.g., `x ∧ y` and `y ∧ x`, `(x ∨ y) ∨ z` and `x ∨ (y ∨ z)`) share the
    exact same e-class via Union-Find, eliminating associative-commutative search explosion.
  - Uphill expansions (e.g., Shannon expansion in Blake's Consensus Theorem) coexist in the
    e-graph alongside original terms without starving shallower branches.
  - Every union edge in the spanning proof forest carries a strictly increasing timestamp:
      * Direct Rule Edge (rule_name, direction, substitution)
      * Congruence Edge  (App(op, args1) == App(op, args2) from strictly earlier child merges)
    Guarantees acyclic, terminating extraction of a concrete `List[ProofStep]` that is then
    independently verified by `EquationalKernel.certify()` and `unroll_to_axioms()`!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .kernel import App, CertifiedTheorem, Const, ProofStep, Term, Var, canonicalize_equation


@dataclass(frozen=True)
class _ProofEdge:
    """One undirected justification edge in the proof spanning forest."""

    src: Term
    dst: Term
    timestamp: int
    kind: str  # "rule" or "cong"
    rule_name: str = ""
    direction: int = 1  # +1 means src -> dst via rule (+1), -1 via rule (-1)
    substitution: Tuple[Tuple[str, Term], ...] = ()


class ProofEGraph:
    """Compact, 100% proof-producing E-Graph over immutable `Term` ASTs."""

    def __init__(self, *, max_nodes: int = 3500) -> None:
        self.max_nodes = max_nodes
        self._parent: Dict[int, int] = {}
        self._classes: Dict[int, List[Tuple[str, Tuple[int, ...], Term]]] = {}
        # Hashcons: (op_or_tag, child_cids) -> (cid, representative_term)
        self._hashcons: Dict[Tuple[str, Tuple[int, ...]], Tuple[int, Term]] = {}
        # Parent index for congruence rebuild: child_cid -> set of (enode_key, owner_cid, concrete_term)
        self._parents_of: Dict[int, List[Tuple[str, Tuple[int, ...], int, Term]]] = {}
        self._term_to_cid: Dict[Term, int] = {}
        self._cid_to_rep: Dict[int, Term] = {}
        self._next_cid: int = 0
        self._pending_merges: List[Tuple[int, int, Term, Term, _ProofEdge]] = []

        # Spanning proof forest over concrete Terms (strictly acyclic by construction!)
        self._proof_parent: Dict[Term, Term] = {}
        self._proof_adj: Dict[Term, List[Tuple[Term, _ProofEdge]]] = {}
        self._time: int = 0

    @property
    def num_nodes(self) -> int:
        return len(self._term_to_cid)

    @property
    def num_classes(self) -> int:
        return len(self._classes)

    def find(self, cid: int) -> int:
        root = cid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[cid] != root:
            nxt = self._parent[cid]
            self._parent[cid] = root
            cid = nxt
        return root

    def _pfind(self, t: Term) -> Term:
        root = t
        while self._proof_parent[root] != root:
            root = self._proof_parent[root]
        while self._proof_parent[t] != root:
            nxt = self._proof_parent[t]
            self._proof_parent[t] = root
            t = nxt
        return root

    def _ensure_proof_node(self, t: Term) -> None:
        if t not in self._proof_parent:
            self._proof_parent[t] = t
            self._proof_adj[t] = []

    def _add_proof_edge(self, edge: _ProofEdge) -> bool:
        """Add an undirected edge to the spanning proof forest ONLY if endpoints aren't yet connected."""
        self._ensure_proof_node(edge.src)
        self._ensure_proof_node(edge.dst)
        r1 = self._pfind(edge.src)
        r2 = self._pfind(edge.dst)
        if r1 == r2:
            return False
        self._proof_parent[r1] = r2
        self._proof_adj[edge.src].append((edge.dst, edge))
        self._proof_adj[edge.dst].append((edge.src, edge))
        return True

    def _node_key(self, term: Term) -> Tuple[str, Tuple[int, ...]]:
        if isinstance(term, Var):
            return (f"V:{term.name}", ())
        if isinstance(term, Const):
            return (f"C:{term.name}", ())
        assert isinstance(term, App)
        child_cids = tuple(self.add(a) for a in term.args)
        return (f"A:{term.op}", child_cids)

    def add(self, term: Term) -> int:
        """Intern concrete `term` into the E-Graph, returning its canonical e-class id."""
        existing = self._term_to_cid.get(term)
        if existing is not None:
            return self.find(existing)

        self._ensure_proof_node(term)
        key = self._node_key(term)
        hit = self._hashcons.get(key)
        if hit is not None:
            cid, rep_term = hit
            cid = self.find(cid)
            self._term_to_cid[term] = cid
            # Link `term` to `rep_term` by congruence (their children already have identical cids!)
            if term != rep_term:
                self._time += 1
                self._add_proof_edge(
                    _ProofEdge(src=term, dst=rep_term, timestamp=self._time, kind="cong")
                )
            # Keep smallest concrete term as representative for compact extraction
            if term.size < self._cid_to_rep[cid].size:
                self._cid_to_rep[cid] = term
            return cid

        cid = self._next_cid
        self._next_cid += 1
        self._parent[cid] = cid
        self._term_to_cid[term] = cid
        self._cid_to_rep[cid] = term
        self._classes[cid] = [(key[0], key[1], term)]
        self._hashcons[key] = (cid, term)
        self._parents_of[cid] = []
        for child_cid in key[1]:
            self._parents_of[self.find(child_cid)].append((key[0], key[1], cid, term))
        return cid

    def are_equal(self, t1: Term, t2: Term) -> bool:
        c1 = self._term_to_cid.get(t1)
        c2 = self._term_to_cid.get(t2)
        return c1 is not None and c2 is not None and self.find(c1) == self.find(c2)

    def union_by_rule(
        self,
        lhs_term: Term,
        rhs_term: Term,
        rule_name: str,
        direction: int,
        substitution: Tuple[Tuple[str, Term], ...],
    ) -> bool:
        """Merge e-classes of `lhs_term` and `rhs_term` justified by a direct rule step."""
        c1 = self.add(lhs_term)
        c2 = self.add(rhs_term)
        if c1 == c2:
            return False
        self._time += 1
        edge = _ProofEdge(
            src=lhs_term,
            dst=rhs_term,
            timestamp=self._time,
            kind="rule",
            rule_name=rule_name,
            direction=direction,
            substitution=substitution,
        )
        return self._merge_classes(c1, c2, edge)

    def _merge_classes(self, c1: int, c2: int, edge: _ProofEdge) -> bool:
        r1 = self.find(c1)
        r2 = self.find(c2)
        if r1 == r2:
            return False
        # Merge smaller e-class into larger e-class
        if len(self._classes[r1]) < len(self._classes[r2]):
            r1, r2 = r2, r1
        self._parent[r2] = r1
        # Keep smallest representative term
        if self._cid_to_rep[r2].size < self._cid_to_rep[r1].size:
            self._cid_to_rep[r1] = self._cid_to_rep[r2]
        self._classes[r1].extend(self._classes[r2])
        del self._classes[r2]
        self._parents_of[r1].extend(self._parents_of[r2])
        del self._parents_of[r2]
        self._add_proof_edge(edge)
        self._pending_merges.append((r1, r2, edge.src, edge.dst, edge))
        return True

    def rebuild(self) -> int:
        """Restore congruence invariant across all touched parent e-nodes."""
        merges = 0
        worklist: Set[int] = set()
        while self._pending_merges:
            r1, _, _, _, _ = self._pending_merges.pop()
            worklist.add(self.find(r1))

        while worklist:
            cid = self.find(worklist.pop())
            parents = self._parents_of.get(cid)
            if not parents:
                continue
            new_parents: List[Tuple[str, Tuple[int, ...], int, Term]] = []
            seen_parent_keys: Set[Tuple[str, Tuple[int, ...], int]] = set()
            for tag, old_kids, owner_cid, concrete_term in parents:
                new_kids = tuple(self.find(k) for k in old_kids)
                owner_root = self.find(owner_cid)
                new_key = (tag, new_kids)
                existing = self._hashcons.get(new_key)
                if existing is None:
                    self._hashcons[new_key] = (owner_root, concrete_term)
                else:
                    ex_cid, ex_term = existing
                    ex_root = self.find(ex_cid)
                    if ex_root != owner_root:
                        self._time += 1
                        cong_edge = _ProofEdge(
                            src=concrete_term,
                            dst=ex_term,
                            timestamp=self._time,
                            kind="cong",
                        )
                        if self._merge_classes(owner_root, ex_root, cong_edge):
                            merges += 1
                            merged_root = self.find(owner_root)
                            worklist.add(merged_root)
                            self._hashcons[new_key] = (merged_root, ex_term if ex_term.size <= concrete_term.size else concrete_term)
                            owner_root = merged_root
                pk = (tag, new_kids, owner_root)
                if pk not in seen_parent_keys:
                    seen_parent_keys.add(pk)
                    new_parents.append((tag, new_kids, owner_root, concrete_term))
            self._parents_of[self.find(cid)] = new_parents
            # Drain any newly queued pending merges into worklist
            while self._pending_merges:
                r1, _, _, _, _ = self._pending_merges.pop()
                worklist.add(self.find(r1))
        return merges

    # ------------------------------------------------------------------
    # E-Matching: Find all pattern substitutions inside the E-Graph
    # ------------------------------------------------------------------
    def ematch(
        self,
        pattern: Term,
        *,
        limit: int = 120,
        target_cids: Optional[Sequence[int]] = None,
    ) -> List[Tuple[int, Dict[str, int]]]:
        """Match `pattern` against e-classes, returning `(root_cid, {var_name: child_cid})`."""
        results: List[Tuple[int, Dict[str, int]]] = []
        roots = list(self._classes.keys()) if target_cids is None else [self.find(c) for c in target_cids]

        def _match_in_class(pat: Term, cid: int, env: Dict[str, int]) -> List[Dict[str, int]]:
            cid = self.find(cid)
            if isinstance(pat, Var):
                prev = env.get(pat.name)
                if prev is None:
                    nxt = dict(env)
                    nxt[pat.name] = cid
                    return [nxt]
                return [env] if self.find(prev) == cid else []
            if isinstance(pat, Const):
                want = f"C:{pat.name}"
                for tag, _, _ in self._classes.get(cid, ()):
                    if tag == want:
                        return [env]
                return []
            assert isinstance(pat, App)
            want = f"A:{pat.op}"
            out: List[Dict[str, int]] = []
            seen_kids: Set[Tuple[int, ...]] = set()
            for tag, kids, _ in self._classes.get(cid, ()):
                if tag != want or len(kids) != len(pat.args):
                    continue
                norm_kids = tuple(self.find(k) for k in kids)
                if norm_kids in seen_kids:
                    continue
                seen_kids.add(norm_kids)
                envs = [env]
                for p_arg, k_cid in zip(pat.args, norm_kids):
                    next_envs: List[Dict[str, int]] = []
                    for e_cur in envs:
                        next_envs.extend(_match_in_class(p_arg, k_cid, e_cur))
                        if len(next_envs) >= 24:
                            break
                    envs = next_envs
                    if not envs:
                        break
                out.extend(envs)
                if len(out) >= 32:
                    break
            return out

        for cid in roots:
            if cid not in self._classes:
                continue
            for env in _match_in_class(pattern, cid, {}):
                results.append((cid, env))
                if len(results) >= limit:
                    return results
        return results

    def rep_term(self, cid: int) -> Term:
        return self._cid_to_rep[self.find(cid)]

    def compact_class_reps(self, max_size: int = 3, max_count: int = 8) -> List[Term]:
        """Compact representative terms currently living in the e-graph (variables prioritized)."""
        reps = list({self._cid_to_rep[cid] for cid in self._classes})
        reps = [t for t in reps if t.size <= max_size]
        reps.sort(key=lambda t: (not isinstance(t, Var), isinstance(t, Const), t.size, str(t)))
        return reps[:max_count]

    # ------------------------------------------------------------------
    # Proof Extraction: Strictly Acyclic Timestamped Spanning-Forest Walk
    # ------------------------------------------------------------------
    def explain(self, start: Term, end: Term) -> List[ProofStep]:
        """Extract an exact, concrete `List[ProofStep]` transforming `start` into `end`.

        Every step is emitted in exact forward order and can be checked independently by
        `EquationalKernel.certify()` and `EquationalKernel.unroll_to_axioms()`.
        """
        if start == end:
            return []
        steps = self._explain_bounded(start, end, max_time=self._time + 1)
        # Re-anchor concrete `result_term`s cleanly along `start`
        return steps

    def _explain_bounded(
        self,
        start: Term,
        end: Term,
        *,
        max_time: int,
    ) -> List[ProofStep]:
        if start == end:
            return []

        # Shortest path in the spanning proof forest using ONLY edges with timestamp < max_time
        queue: deque[Term] = deque([start])
        prev: Dict[Term, Optional[Tuple[Term, _ProofEdge]]] = {start: None}
        found = False
        while queue:
            u = queue.popleft()
            if u == end:
                found = True
                break
            for v, edge in self._proof_adj.get(u, ()):
                if edge.timestamp >= max_time or v in prev:
                    continue
                prev[v] = (u, edge)
                queue.append(v)

        if not found:
            raise RuntimeError(f"E-Graph proof extraction could not connect '{start}' to '{end}' (max_time={max_time})")

        # Reconstruct path of (u, v, edge)
        path: List[Tuple[Term, Term, _ProofEdge]] = []
        cur = end
        while cur != start:
            rec = prev[cur]
            assert rec is not None
            par, edge = rec
            path.append((par, cur, edge))
            cur = par
        path.reverse()

        all_steps: List[ProofStep] = []
        running = start
        for u, v, edge in path:
            if edge.kind == "rule":
                # If traversing edge.src -> edge.dst, use edge.direction; if reversed, negate!
                eff_dir = edge.direction if u == edge.src else -edge.direction
                all_steps.append(
                    ProofStep(
                        rule_name=edge.rule_name,
                        direction=eff_dir,
                        position=(),
                        substitution=edge.substitution,
                        result_term=v,
                    )
                )
                running = v
            else:
                # Congruence edge: u = App(op, u_args), v = App(op, v_args)
                assert isinstance(u, App) and isinstance(v, App) and u.op == v.op and len(u.args) == len(v.args)
                cur_t = running
                for idx, (ua, va) in enumerate(zip(u.args, v.args)):
                    if ua == va:
                        continue
                    sub_steps = self._explain_bounded(ua, va, max_time=edge.timestamp)
                    for st in sub_steps:
                        pos = (idx,) + st.position
                        cur_t = cur_t.replace((idx,), st.result_term)
                        all_steps.append(
                            ProofStep(
                                rule_name=st.rule_name,
                                direction=st.direction,
                                position=pos,
                                substitution=st.substitution,
                                result_term=cur_t,
                            )
                        )
                running = cur_t
        return _shortcut_proof_loops(start, all_steps)


def _shortcut_proof_loops(start: Term, steps: List[ProofStep]) -> List[ProofStep]:
    """Remove any cyclic detour `A -> ... -> A` from an extracted proof (preserves 100% soundness!)."""
    out: List[ProofStep] = []
    seen_pos: Dict[Term, int] = {start: 0}
    for st in steps:
        res = st.result_term
        if res in seen_pos:
            cut = seen_pos[res]
            # Roll back detour steps and their seen entries
            removed = out[cut:]
            out = out[:cut]
            for rm in removed:
                seen_pos.pop(rm.result_term, None)
            seen_pos[res] = len(out)
        else:
            out.append(st)
            seen_pos[res] = len(out)
    return out


def _count_var(term: Term, var_name: str) -> int:
    if isinstance(term, Var):
        return 1 if term.name == var_name else 0
    if isinstance(term, App):
        return sum(_count_var(a, var_name) for a in term.args)
    return 0


def _is_symmetric(rule: CertifiedTheorem) -> bool:
    return canonicalize_equation(rule.lhs, rule.rhs) == canonicalize_equation(rule.rhs, rule.lhs)


def egraph_prove(
    lhs: Term,
    rhs: Term,
    rules: Sequence[CertifiedTheorem],
    *,
    score_rule: Optional[Callable[[str, int], float]] = None,
    max_iters: int = 8,
    max_nodes: int = 3500,
    max_term_size: int = 26,
) -> Tuple[Optional[List[ProofStep]], int]:
    """Run cortical-scheduled Equality Saturation to prove `lhs = rhs`.

    Returns `(proof_steps_or_None, total_rewrites_applied)`.
    Every extracted proof is concrete and ready for `EquationalKernel.certify()`.
    """
    if lhs == rhs:
        return [], 0

    eg = ProofEGraph(max_nodes=max_nodes)
    eg.add(lhs)
    eg.add(rhs)
    # Seed compact subterms of lhs and rhs explicitly (already added recursively by `add`)
    total_applied = 0

    # Partition rules into:
    #   1. Structural/shrinking (0 free vars, non-expanding or size-neutral like comm/assoc/absorb/elim)
    #   2. Expanding bridges (0 free vars expanding like distrib, or conserved-pair free-var rules like shannon_split/or_comp/add_inv)
    rule_actions: List[Tuple[float, CertifiedTheorem, int, Tuple[str, ...]]] = []
    for r in rules:
        dirs = (1,) if _is_symmetric(r) else (1, -1)
        for d in dirs:
            src, dst = (r.lhs, r.rhs) if d == 1 else (r.rhs, r.lhs)
            free_vars = tuple(sorted(set(dst.variables()) - set(src.variables())))
            if len(free_vars) > 2:
                continue
            # Universal algebraic pruning: never reverse linear-free-var absorbing rules
            if free_vars and any(_count_var(dst, fv) < 2 for fv in free_vars):
                continue
            # Cortical priority + prefer shrinking/structural rules first
            c_score = score_rule(r.name, d) if score_rule is not None else 0.0
            size_delta = dst.size - src.size
            prio = size_delta + (4.0 * len(free_vars)) - 1.2 * c_score
            rule_actions.append((prio, r, d, free_vars))
    rule_actions.sort(key=lambda item: item[0])

    # Pre-collect compact variables & subterms from (lhs, rhs) for conserved-pair bridge rules
    goal_vars: List[Term] = []
    seen_v: Set[Term] = set()
    for vn in lhs.variables() + rhs.variables():
        vt = Var(vn)
        if vt not in seen_v:
            seen_v.add(vt)
            goal_vars.append(vt)

    # Record original subterm e-classes of (lhs, rhs) so bridge/expanding rules stay focused on goal subterms!
    seed_cids: List[int] = list(eg._classes.keys())
    seed_cids.sort(key=lambda c: (eg.rep_term(c).size, str(eg.rep_term(c))))

    # Partition into (a) shrinking/structural (0 free vars, dst <= src) and (b) bridge/expanding rules
    shrinking_structural: List[Tuple[float, CertifiedTheorem, int]] = []
    bridge_expanding: List[Tuple[float, CertifiedTheorem, int, Tuple[str, ...]]] = []
    for prio, r, d, fvs in rule_actions:
        src_pat, dst_pat = (r.lhs, r.rhs) if d == 1 else (r.rhs, r.lhs)
        if not fvs and dst_pat.size <= src_pat.size:
            shrinking_structural.append((prio, r, d))
        else:
            # Skip non-axiom bloated reverse rules unless they are compact conserved-pair bridges
            if not r.is_axiom and dst_pat.size > 8:
                continue
            bridge_expanding.append((prio, r, d, fvs))

    def _run_structural_pass(rounds: int) -> bool:
        nonlocal total_applied
        for _ in range(rounds):
            if eg.are_equal(lhs, rhs) or eg.num_nodes >= max_nodes:
                return eg.are_equal(lhs, rhs)
            pending: List[Tuple[Term, Term, str, int, Tuple[Tuple[str, Term], ...]]] = []
            for _, rule, direction in shrinking_structural:
                if eg.num_nodes + len(pending) >= max_nodes:
                    break
                src_pat, dst_pat = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
                mlim = 140 if dst_pat.size < src_pat.size else 100
                for _, cid_env in eg.ematch(src_pat, limit=mlim):
                    term_env = {k: eg.rep_term(v) for k, v in cid_env.items()}
                    u = src_pat.substitute(term_env)
                    v = dst_pat.substitute(term_env)
                    if u != v and u.size <= max_term_size and v.size <= max_term_size:
                        if not eg.are_equal(u, v):
                            pending.append((u, v, rule.name, direction, tuple(sorted(term_env.items()))))
            changed = False
            for u, v, rname, rdir, rsub in pending:
                if eg.num_nodes >= max_nodes:
                    break
                if eg.union_by_rule(u, v, rname, rdir, rsub):
                    total_applied += 1
                    changed = True
                    if eg.are_equal(lhs, rhs):
                        return True
            eg.rebuild()
            if eg.are_equal(lhs, rhs):
                return True
            if not changed:
                break
        return eg.are_equal(lhs, rhs)

    # Phase A: Pure shrinking + AC/structural saturation first (zero bloat!)
    if _run_structural_pass(min(3, max_iters)):
        return eg.explain(lhs, rhs), total_applied

    # Phase B: Focused bridge/expanding rounds strictly anchored on compact goal e-classes,
    # each followed by full shrinking + AC/structural saturation!
    bridge_rounds = max(1, (max_iters - 2) // 2)
    for b_it in range(bridge_rounds):
        if eg.are_equal(lhs, rhs) or eg.num_nodes >= max_nodes:
            break
        pending_b: List[Tuple[Term, Term, str, int, Tuple[Tuple[str, Term], ...]]] = []
        focus_cids = list({eg.find(c) for c in seed_cids})
        if b_it > 0:
            # Also include compact newly created e-classes on later bridge rounds
            extra = [cid for cid in eg._classes if eg.rep_term(cid).size <= 5][:12]
            focus_cids = list({eg.find(c) for c in focus_cids + extra})

        bridge_cands = list(goal_vars)
        for rep in eg.compact_class_reps(max_size=3, max_count=6):
            if rep not in bridge_cands:
                bridge_cands.append(rep)
        bridge_cands = bridge_cands[:6]

        for _, rule, direction, free_vars in bridge_expanding:
            if eg.num_nodes + len(pending_b) >= max_nodes:
                break
            src_pat, dst_pat = (rule.lhs, rule.rhs) if direction == 1 else (rule.rhs, rule.lhs)
            target_cids = focus_cids if (isinstance(src_pat, Var) or b_it == 0) else None
            per_rule_cap = 12 if free_vars else 20
            added_here = 0

            for _, cid_env in eg.ematch(src_pat, limit=24, target_cids=target_cids):
                if added_here >= per_rule_cap:
                    break
                term_env = {k: eg.rep_term(v) for k, v in cid_env.items()}
                if not free_vars:
                    u = src_pat.substitute(term_env)
                    v = dst_pat.substitute(term_env)
                    if u != v and u.size <= max_term_size and v.size <= max_term_size:
                        if not eg.are_equal(u, v):
                            pending_b.append((u, v, rule.name, direction, tuple(sorted(term_env.items()))))
                            added_here += 1
                elif len(free_vars) == 1:
                    fv = free_vars[0]
                    u_base = src_pat.substitute(term_env)
                    # Skip trivial expansions of bare constants with Var-root rules (e.g. expanding 0)
                    if isinstance(src_pat, Var) and isinstance(u_base, Const):
                        continue
                    u_vars = set(u_base.variables())
                    cands = [c for c in goal_vars if isinstance(c, Var) and c.name not in u_vars]
                    if not cands:
                        cands = bridge_cands[:4]
                    for cand in cands[:4]:
                        if added_here >= per_rule_cap:
                            break
                        env2 = dict(term_env)
                        env2[fv] = cand
                        u = src_pat.substitute(env2)
                        v = dst_pat.substitute(env2)
                        if u != v and u.size <= max_term_size and v.size <= max_term_size:
                            if not eg.are_equal(u, v):
                                pending_b.append((u, v, rule.name, direction, tuple(sorted(env2.items()))))
                                added_here += 1
                elif len(free_vars) == 2 and b_it == 0:
                    fv0, fv1 = free_vars
                    vc = goal_vars[:3] if goal_vars else bridge_cands[:3]
                    for c0 in vc:
                        for c1 in vc:
                            if added_here >= per_rule_cap:
                                break
                            env2 = dict(term_env)
                            env2[fv0] = c0
                            env2[fv1] = c1
                            u = src_pat.substitute(env2)
                            v = dst_pat.substitute(env2)
                            if u != v and u.size <= max_term_size and v.size <= max_term_size:
                                if not eg.are_equal(u, v):
                                    pending_b.append((u, v, rule.name, direction, tuple(sorted(env2.items()))))
                                    added_here += 1

        for u, v, rname, rdir, rsub in pending_b:
            if eg.num_nodes >= max_nodes:
                break
            if eg.union_by_rule(u, v, rname, rdir, rsub):
                total_applied += 1
                if eg.are_equal(lhs, rhs):
                    break
        eg.rebuild()
        if eg.are_equal(lhs, rhs):
            return eg.explain(lhs, rhs), total_applied

        if _run_structural_pass(4):
            return eg.explain(lhs, rhs), total_applied

    if eg.are_equal(lhs, rhs):
        return eg.explain(lhs, rhs), total_applied
    return None, total_applied
