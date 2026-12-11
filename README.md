# LivingTheorem (v3)

A self-growing, **gradient-free**, sleep-compressing **formal theorem prover** powered by the **LivingGraph** cognitive architecture.

Starting from **bare mathematical axioms alone** (**zero backpropagation, zero pretrained weights, zero neural parameters at birth**), `LivingTheorem` proves theorems inside a tiny **100% sound mechanical first-order kernel**, crystallizes reusable lemmas & executable `SEQ` macro-tactics during offline `sleep()`, mines compact subproof chunks, retroactively inter-reduces old scaffolding, and scales across **20 real axiomatic, inductive, algebraic, and TPTP benchmark systems (207 / 207 theorems solved — 100%, every proof mechanically verified)**.

---

## Core Architecture (v3)

```mermaid
flowchart LR
    DNA["Compact Genome (DNA)\nNo weight matrices"] --> C["LivingGraph Cortex v2\n24-D Diff Prototypes +\nSymbol-Indexed Premise Selection"]
    AX["Bare Base Axioms\n(1 to 36 Axioms)"] --> K["Trusted First-Order Kernel v2\nEquational + Horn + Multi-IH Induction\n100% Sound Verifier (+1 / -1)"]
    C -- "Prototype Q(lambda) +\nExecutable SEQ Macros" --> W["4-Stage Wake Prover\n1. Bidirectional Cortical A* + Macros\n2. Proof-Producing E-Graph v2\n3. LPO Given-Clause Superposition\n4. Horn + Multi-IH Induction +\n   Boyer-Moore Auto-Conjecturing"]
    W --> K
    K -- "Verified Proof (+1)\nor Dead-End (-0.5)" --> C
    C --> S["Offline Sleep Consolidation\n1. Crystallize Verified Lemmas\n2. Subproof Chunk Mining\n3. Mine Executable SEQ Macros\n4. LPO Retroactive Inter-Reduction\n5. Active Forgetting (Hard Cap)"]
    S --> LIB["Auditable Lemma Library\nExact Epoch, Origin, & Unroll Cost"]
    LIB --> W
```

1. **Trusted First-Order Kernel v2 (`living_theorem/kernel.py`):** Minimal, 100% sound proof checker supporting:
   - Pure equational rewriting with full `unroll_to_axioms()` re-verification on a fresh bare-axiom-only kernel (zero hallucinated steps possible).
   - **Horn conditional deduction** (`ConditionalRule`, `certify_by_conditional()`).
   - **Generalized Multi-Constructor Skolem-Isolated Structural Induction** (`DatatypeSchema`, `certify_by_datatype_induction()`) supporting `Nat`, `List`, and **2-IH branching `BinTree`** datatypes — mechanically rejecting circular, missing-branch, or malformed induction proofs.
   - Robinson MGU `unify()`, **Plotkin (1970) Anti-Unification** (`anti_unify()`), and **Kamin–Lévy Lexicographic Path Ordering** (`lpo_greater()`, `orient_equation_lpo()`).
2. **Proof-Producing E-Graph v2 (`living_theorem/egraph.py`):** Nieuwenhuis–Oliveras timestamped congruence closure with **symbol-indexed e-matching**, **2-phase LPO-aware cortical saturation**, **weighted Dijkstra proof extraction**, and a **peephole proof optimizer** that eliminates cycles and commutes disjoint subterm rewrites to cancel inverse pairs. Solves **Blake's Consensus Theorem** with all 31 Boolean rules in **24.7 ms** (`13` steps / `264` verified bare steps — **18.5× faster** and **2.7× cleaner** than v1).
3. **LPO Given-Clause Superposition + Forward Demodulation (`living_theorem/completion.py`):** Prover9/Vampire-style proof-producing completion with **Axioms-First + 4:1 Weight:Age selection** and certified forward demodulation. Cracks **Tarski's 1938 Single-Axiom Abelian Group** (`5/5` in `200 ms`, unrolled to `3–13` bare steps from literally 1 axiom & 0 constants) and proves **Cold Zero-Hint TPTP `RNG001-1` Boolean Ring Commutativity** (`x * y = y * x` in `4.6 s`, unrolled to **109 bare Ring axiom steps** with zero curriculum hints).
4. **LivingGraph Cortex v2 (`living_theorem/cortex.py`):**
   - **24-D Diff-Motif Localized Prototypes:** Starts completely empty (`0` prototypes) and sprouts localized receptive fields updated via local Three-Factor Dopamine TD(λ) from exact `+1 / -1` verifier feedback (zero backprop).
   - **Symbol-Indexed Premise Selection:** 2-hop symbol-reachability filter keeping multi-domain search tractable even with 36 simultaneous base axioms (**25.3× speedup** on the 36-Axiom Mega-Brain).
   - **Executable `SEQ` Macro-Tactics & Subproof Chunking:** Mines recurring multi-rule chains during `sleep()` and executes them directly as multi-step jumps inside Wake A* search, alongside subproof chunk extraction and LPO retroactive inter-reduction.
   - **100% Native Interpretability:** Every learned lemma records exact provenance (`origin`, `born_epoch`, `bare_axiom_steps`, `uses`, `utility`), and `explain_choice()` inspects the exact prototypes voting for any step.
5. **Boyer–Moore / HipSpec Auto-Conjecturing (`living_theorem/prover.py`):** When an inductive proof branch stalls, strict LPO normalization (`lpo_greater`) and reverse-IH subterm surfacing automatically propose and inductively prove missing helper lemmas — proving **COLD `rev(rev(xs)) = xs`** from 4 bare List definitions alone by autonomously inventing `rev(x ++ (y :: nil)) = y :: rev(x)`.

---

## Head-to-Head Benchmark (5 Seeds, 16-Theorem Group Theory Ladder from 3 Bare Axioms)

All provers use the **exact same 450-expansion budget per theorem**, with every proof independently unrolled to the 3 bare axioms (`assoc`, `id_r`, `inv_r`) and verified (`python3 -m benchmarks.run_benchmark`):

| Prover *(5 seeds, 3 bare right-axioms → 16 theorems)* | Solved | Deep (Tiers 3–4) | Total Expansions | Avg Compression | Max Bare-Axiom Proof | Time | RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LivingTheorem (Full)`** *(0 backprop, self-growing)* | **16.0 / 16** | **8.0 / 8** | **345.0** *(11.9× fewer)* | **8.36×** | **86 steps** | **601 ms** | **7.6 KB** |
| `LivingTheorem (- Active Forget)` | 16.0 / 16 | 8.0 / 8 | 345.0 | 8.36× | 86 steps | 624 ms | 7.6 KB |
| `LivingTheorem (- Cortical TD)` *(sleep lemmas only)* | 16.0 / 16 | 8.0 / 8 | 540.0 *(1.57× worse)* | 12.99× | 179 steps *(2.08× noisier)* | 799 ms | 1.3 KB |
| `LivingTheorem (- Sleep Lemmas)` *(cortical TD only)* | 8.0 / 16 | 3.0 / 8 | 4,124.0 | 1.00× | 10 steps | 1,754 ms | 6.1 KB |
| `Gradient MLP-REINFORCE (AdamW, 64-64)` | 8.0 / 16 | 3.0 / 8 | 4,115.2 | 1.00× | 10 steps | 1,648 ms | 24.0 KB |
| `Flat Bare-Axiom Search` | 8.0 / 16 | 3.0 / 8 | 4,135.0 | 1.00× | 10 steps | 1,210 ms | 0.4 KB |

- **Why LivingTheorem beats AdamW MLP-REINFORCE:** Without sleep lemma crystallization, both flat search and `AdamW MLP-REINFORCE` hit an exponential wall at **8/16** (`0/4` Tier-4 theorems beyond 10 steps, **4,115 expansions**). Full `LivingTheorem` solves **16/16 (100%)** in **11.9× fewer expansions**, **2.7× less wall time**, and **3.2× less RAM** (`7.6 KB` vs `24.0 KB`).
- **Why Cortical TD(λ) + Executable `SEQ` Macros matter:** Removing cortical guidance (`- Cortical TD`) increases search expansions by **1.57×** (`540` vs `345`), slows search by **1.33×**, and bloats underlying bare-axiom proofs by **2.08×** (`179` vs `86` steps on `commutator_inv`).

---

## Grand Evaluation: 20 Real Axiomatic, Inductive & TPTP Systems (207 / 207 Solved!)

Run `python3 train_real_theories.py` to evaluate `LivingTheorem` across **20 distinct real mathematical & CS axiom systems** (**207 / 207 = 100.0%** vs. **127 / 207 = 61.4%** for Flat Bare-Axiom Search; `31,547` vs `69,194` expansions; 100% mechanically verified):

| # | Real Axiomatic / TPTP System | Bare Axioms | LivingTheorem | Flat Search | Expansions | Max Bare Proof | Time | RAM | Flagship Proved Theorems |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Group Theory** *(right axioms only)* | 3 | **16 / 16** | 8 / 16 | **354** vs 6,137 | **86** *(in 4)* | 619 ms | 7.7 KB | `left_inv`, `socks_and_shoes`, `commutator_inv` |
| 2 | **Boolean Algebra** *(Huntington/TPTP)* | 10 | **22 / 22** | 11 / 22 | **2,387** vs 7,847 | **264** *(E-Graph v2)* | 4.9 s | 12.8 KB | `shannon_split`, **De Morgan 1 & 2**, **Blake's Consensus** |
| 3 | **Ring Theory** *(bare ring axioms)* | 7 | **15 / 15** | 6 / 15 | **1,050** vs 6,331 | **62** | 1.7 s | 7.9 KB | `x * 0 = 0`, `x * (-y) = -(x*y)`, **`(-x) * (-y) = x * y`** |
| 4 | **SKI Combinatory Logic** *(`S`, `K` only)* | 2 | **11 / 11** | 11 / 11 | **62** vs 127 | **10** | 48 ms | 5.0 KB | `I`, `KI`, `B` (compose), `M`, `T`, **`C` (`flip`)** |
| 5 | **Peano Natural Number Game** *(Induction)* | 4 | **12 / 12** | 6 / 12 | **1,112** vs 4,543 | **42** | 427 ms | 4.1 KB | `add_assoc`, **`add_comm`**, `mul_distrib_l`, **`mul_comm`**, **`mul_assoc`** |
| 6 | **TPTP `GRP002-1`** *(Exp-2 Groups)* | 4 | **5 / 5** | 4 / 5 | **240** vs 769 | **12** | 358 ms | 2.9 KB | `x * x = e ⇒ x * y = y * x` (**Abelian!**) |
| 7 | **TPTP `RNG001-1`** *(Boolean Rings)* | 8 | **9 / 9** | 4 / 9 | **1,045** vs 3,513 | **50** | 1.6 s | 4.9 KB | `x * x = x ⇒ x + x = 0 ∧ x * y = y * x` (**Commutative!**) |
| 8 | **TPTP `BOO001-1`** *(Horn Boolean)* | 10 | **7 / 7** | 5 / 7 | **1,670** vs 2,896 | **135** | 4.1 s | 5.8 KB | **De Morgan 1 & 2** via Horn `comp_unique` |
| 9 | **TPTP `LAT001-1`** *(Lattice Theory)* | 6 | **5 / 5** | 5 / 5 | **25** vs 168 | **4** | 17 ms | 2.2 KB | Idempotence (`x ∨ x = x`, `x ∧ x = x`) from absorption |
| 10 | **TPTP Tarski 1938** *(Single Axiom!)* | **1** | **5 / 5** | 0 / 5 | **739** vs 3,500 | **13** | 200 ms | 1.9 KB | `x/(x/y)=y`, `x/x=y/y`, `(x/y)/z=(x/z)/y` from **1 axiom** |
| 11 | **Functional List Algebra** *(List Ind.)* | 10 | **11 / 11** | 5 / 11 | 8,124 vs 6,136 | **85** | 4.2 s | 3.0 KB | `app_assoc`, `len_rev`, `rev_app`, **COLD `rev(rev(xs))=xs`** |
| 12 | **Binary Tree Algebra** *(2-IH Tree Ind.)* | 12 | **9 / 9** | 5 / 9 | 7,471 vs 6,539 | **70** | 3.5 s | 2.5 KB | `mirror(mirror(t))=t`, `size_mirror`, `inorder_mirror` |
| 13 | **Peano Power World** *(Exponentiation)* | 6 | **16 / 16** | 8 / 16 | **2,110** vs 6,141 | **246** | 1.2 s | 3.0 KB | `pow_add`, `mul_pow`, **`(a^m)^n = a^(m*n)`** |
| 14 | **Huntington 1933 Minimal** *(3-Axiom)* | 3 | **5 / 5** | 5 / 5 | **10** vs 10 | **3** | 20 ms | 1.1 KB | Minimal Huntington/Robbins algebraic consequences |
| 15 | **Commutative Ring Polynomials** | 7 | **13 / 13** | 8 / 13 | **1,581** vs 3,624 | **56** | 2.8 s | 7.7 KB | **`(x+y)² = x²+2xy+y²`**, **`(x+y)(x-y) = x²-y²`** |
| 16 | **Involutive Monoid / \*-Algebra** | 5 | **6 / 6** | 6 / 6 | **28** vs 521 | **6** | 17 ms | 3.0 KB | `(x*y)† = y†*x†`, `e† = e`, `((x*y)*z)†` |
| 17 | **Category Theory & Monad Laws** | 10 | **5 / 5** | 5 / 5 | **163** vs 614 | **10** | 161 ms | 3.6 KB | Functor fusion, **Kleisli composition associativity** |
| 18 | **Kleene / Regex Semiring Algebra** | 15 | **8 / 8** | 6 / 8 | **2,134** vs 3,420 | **29** | 2.0 s | 7.9 KB | Denesting, star-idempotence, `(a+b)*` regular laws |
| 19 | **Quasigroup / Loop Algebra** | 6 | **7 / 7** | 7 / 7 | **14** vs 16 | **3** | 15 ms | 2.7 KB | Left/right division cancellation & loop identities |
| 20 | **Mega-Unified 36-Axiom Brain** | **36** | **20 / 20** | 12 / 20 | **1,228** vs 6,342 | **86** | 1.7 s | 16.2 KB | 5 interleaved math worlds simultaneously (36 axioms!) |
| — | **GRAND TOTAL (20 THEORIES)** | — | **207 / 207** | **127 / 207** | **31,547** vs **69,194** | **264** | — | — | **100% kernel-verified (0 backprop)** |

### Cold Zero-Hint Proving (Zero Curriculum — Only Bare Axioms!)

No easy warm-up problems or ordered curriculum hints — `LivingTheorem` runs unsupervised axiom discovery / LPO superposition straight from bare axioms and then tackles deep unseen targets cold:

| Cold Zero-Hint Benchmark *(0 curriculum hints)* | LivingTheorem (COLD) | Flat Bare Search | Highlight |
| :--- | :---: | :---: | :--- |
| **Group Theory** *(3 bare axioms → 7 deep targets)* | **7 / 7** | 0 / 7 | Proves `socks_and_shoes`, `commutator_inv`, `triple_inv` cold |
| **Ring Theory** *(7 bare axioms → 8 deep targets)* | **8 / 8** | 0 / 8 | Proves `x*0=0`, `(-x)*(-y)=x*y`, `neg_distrib_sub` cold |
| **Boolean Algebra** *(10 bare axioms → 7 deep targets)* | **7 / 7** | 4 / 7 | Proves `shannon_split`, `elim_or`, `double_not` cold |
| **TPTP `GRP002-1`** *(4 bare axioms → `x*y = y*x`)* | **1 / 1** | 0 / 1 | Proves Exp-2 Group Abelianity cold |
| **TPTP `RNG001-1` COLD** *(8 bare axioms → `x*y = y*x`)* | **1 / 1** | 0 / 1 | **Boolean Ring Commutativity** unrolled to **109 bare steps** in **4.6 s** |
| **TOTAL COLD ZERO-HINT** | **24 / 24 (100%)** | **4 / 24 (16.7%)** | **Zero hints, zero curriculum, 100% verified** |

### 36-Axiom Mega-Brain Premise Selection Ablation

Mixing Group Theory, Ring Theory, Boolean Algebra, SKI Logic, and Lattice Theory into one 36-axiom knowledge base directly validates symbol-indexed premise selection:

| Mega-Unified 36-Axiom Setting | Solved | Total Expansions | Wall Time |
| :--- | :---: | :---: | :---: |
| **`use_premise_selection=True`** *(2-hop symbol filter)* | **20 / 20 (100%)** | **1,228** | **1,617 ms** (**25.3× faster**) |
| `use_premise_selection=False` *(all 36 axioms + lemmas)* | 14 / 20 (70%) | 4,920 | 40,976 ms |

---

## Flagship Kernel-Verified Proofs

### 1. Cold `rev(rev(xs)) = xs` via Boyer–Moore Auto-Conjecturing

Given only 4 bare List definitions (`app_nil`, `app_cons`, `rev_nil`, `rev_cons`) and **zero intermediate lemmas**, the inductive step stalls at `rev(rev(t) ++ (h :: nil))`. `LivingTheorem` autonomously conjectures **`auto_conj_3`: `rev(x ++ (y :: nil)) = y :: rev(x)`**, proves it by List induction, and finishes `rev(rev(xs)) = xs`:

```text
Theorem auto_conj_3:  rev(x ++ (y :: nil)) = y :: rev(x)
  [origin=induction:List:x, epoch=0, branches=2]
  Branch (x = nil):
    rev(nil ++ (y :: nil))
  = rev(y :: nil)                                 by app_nil (→) @ 0
  = rev(nil) ++ (y :: nil)                        by rev_cons (→) @ root
  = nil ++ (y :: nil)                             by rev_nil (→) @ 0
  = y :: nil                                      by app_nil (→) @ root
  = y :: rev(nil)                                 by rev_nil (←) @ 1
  Branch (x = __ind_x_cons_0 :: __ind_x_cons_1):
    rev((__ind_x_cons_0 :: __ind_x_cons_1) ++ (y :: nil))
  = rev(__ind_x_cons_0 :: (__ind_x_cons_1 ++ (y :: nil)))          by app_cons (→) @ 0
  = rev(__ind_x_cons_1 ++ (y :: nil)) ++ (__ind_x_cons_0 :: nil)   by rev_cons (→) @ root
  = (y :: rev(__ind_x_cons_1)) ++ (__ind_x_cons_0 :: nil)          by IH_0 (→) @ 0
  = y :: (rev(__ind_x_cons_1) ++ (__ind_x_cons_0 :: nil))          by app_cons (→) @ root
  = y :: rev(__ind_x_cons_0 :: __ind_x_cons_1)                     by rev_cons (←) @ 1

Theorem rev_rev:  rev(rev(xs)) = xs
  [origin=induction:List:xs, epoch=1, branches=2]
  Branch (xs = nil):
    rev(rev(nil))
  = rev(nil)                                      by rev_nil (→) @ 0
  = nil                                           by rev_nil (→) @ root
  Branch (xs = __ind_xs_cons_0 :: __ind_xs_cons_1):
    rev(rev(__ind_xs_cons_0 :: __ind_xs_cons_1))
  = rev(rev(__ind_xs_cons_1) ++ (__ind_xs_cons_0 :: nil))   by rev_cons (→) @ 0
  = __ind_xs_cons_0 :: rev(rev(__ind_xs_cons_1))            by auto_conj_3 (→) @ root
  = __ind_xs_cons_0 :: __ind_xs_cons_1                      by IH_0 (→) @ 1
```

### 2. Group Theory `commutator_inv` (Compressed **21.5×** from **86 verified bare-axiom steps** to **4 readable steps**)

```text
Theorem commutator_inv:  ((x * y) * (x⁻¹ * y⁻¹))⁻¹ = (y * x) * (y⁻¹ * x⁻¹)
  [origin=goal_proof, epoch=18, compressed_steps=4, bare_axiom_steps=86]
    ((x * y) * (x⁻¹ * y⁻¹))⁻¹
  = ((x * y) * (y * x)⁻¹)⁻¹      by socks_and_shoes (←) @ 0.1
  = (y * x)⁻¹⁻¹ * (x * y)⁻¹      by socks_and_shoes (→) @ root
  = (y * x) * (x * y)⁻¹          by double_inv (→) @ 0
  = (y * x) * (y⁻¹ * x⁻¹)        by socks_and_shoes (→) @ 1
```

---

## Honest Limitations & Next Research Frontier

- **Native AC-Unification (Huntington 1933 `¬¬x = x` & the Robbins Problem):** While `LivingTheorem v3`'s LPO Given-Clause Superposition cracks **Tarski 1938 Single-Axiom Groups** and **Cold Zero-Hint `RNG001-1` Boolean Ring Commutativity**, pure 3-axiom associative-commutative superposition puzzles like **Huntington 1933 `¬¬x = x`** and the **Robbins Problem** still blow up under standard syntactic Robinson unification because `or_comm` + `or_assoc` spawn `2^k` equivalent clause permutations. Closing that frontier cleanly requires **native AC-unification** (solving linear Diophantine equations modulo AC inside `unify`) without compromising the small trusted kernel.
- **Full First-Order Quantifiers:** The kernel currently targets equational logic, Horn clauses, and multi-constructor structural induction (the core of algebraic & functional verification), not full arbitrary-alternation FOL (`∀∃∀`).

---

## Repository Structure

```text
living-theorem/
├── demo.py                      # Interactive showcase (curiosity + 16 Group + 6 Peano)
├── train_real_theories.py       # 20-theory grand suite (207/207) + Cold Zero-Hint suite (24/24)
├── living_theorem/
│   ├── genome.py                # Compact evolvable DNA rulebook (zero weight matrices)
│   ├── kernel.py                # Trusted Kernel v2 (equational, Horn, Multi-IH induction, LPO, Plotkin LGG)
│   ├── egraph.py                # Proof-producing E-Graph v2 (symbol-indexed, Dijkstra, peephole optimizer)
│   ├── completion.py            # Proof-producing LPO Given-Clause Superposition + Forward Demodulation
│   ├── cortex.py                # LivingGraph Cortex v2 (24-D diff prototypes, premise selection, subproof chunking)
│   ├── prover.py                # 4-stage Wake-Sleep prover + Boyer-Moore auto-conjecturing + discovery
│   ├── theories.py              # Group, Boolean, Ring, SKI, Peano, & Natural Number Game
│   ├── tptp.py                  # Classic TPTP benchmarks (GRP002-1, RNG001-1, BOO001-1, LAT001-1, Tarski 1938)
│   └── domains.py               # 10 additional real domains (Lists, BinTree, Power, CommRing, Monads, Kleene, Mega-36)
├── benchmarks/
│   ├── baselines.py             # AdamW MLP-REINFORCE neural tactic baseline
│   ├── run_benchmark.py         # 5-seed head-to-head benchmark + ablations
│   └── results.json             # Recorded 5-seed benchmark results
└── tests/
    ├── test_kernel.py           # 9 soundness tests (equational, Horn, 2-IH BinTree, LPO/Plotkin, forgery rejection)
    └── test_prover.py           # 14 end-to-end tests (20 theories, Cold rev_rev, Cold RNG001, Tarski 1-axiom, Mega-36)
```

## Quickstart

```bash
python3 demo.py                               # Interactive Group Theory & Peano showcase
python3 train_real_theories.py                # Run all 20 axiom systems (207/207) + Cold Zero-Hint (24/24)
python3 -m unittest discover -s tests -v      # Run all 23 soundness & end-to-end unit tests
python3 -m benchmarks.run_benchmark           # Reproduce the 5-seed Group Theory benchmark
```
