# LivingTheorem

A self-growing, **gradient-free**, sleep-compressing **formal theorem prover** powered by the **LivingGraph** cognitive architecture.

Starting from **only 3 bare Group Theory right-axioms** (`assoc`, `id_r`, `inv_r` — **zero pre-given theorems, zero backpropagation, zero neural weights at birth**), `LivingTheorem` proves theorems inside a tiny **100% sound mechanical equational kernel**, crystallizes reusable lemmas & `SEQ` macro-tactics during offline `sleep()`, prunes redundant clutter via active forgetting, and stacks those lemmas to prove deep **24–98 bare-axiom-step theorems** (like *Socks-and-Shoes* and *Commutator Inverse*) in **2–4 human-readable steps** — independently unrolled and verified all the way back down to the 3 bare axioms.

---

## Core Architecture

```mermaid
flowchart LR
    DNA["Compact Genome (DNA)\nNo weight matrices"] --> C["LivingTheoremCortex\n(Gradient-Free LivingGraph)"]
    AX["3 Bare Axioms\nassoc, id_r, inv_r"] --> K["Trusted Equational Kernel\n100% Sound Verifier (+1 / -1)"]
    C -- "Prototype Q(lambda) +\nSEQ Macro-Tactics" --> W["Wake: Bidirectional\nGuided Proof Search"]
    W --> K
    K -- "Verified Proof (+1)\nor Dead-End (-0.5)" --> C
    C --> S["Offline Sleep Consolidation\n1. Crystallize Verified Lemmas\n2. Mine SEQ Macro-Tactics\n3. Active Forgetting (Cap)"]
    S --> LIB["Auditable Lemma Library\nExact Epoch, Origin, & Compression"]
    LIB --> W
```

1. **Trusted First-Order Kernel (`living_theorem/kernel.py`):** Minimal, 100% sound proof checker supporting pure equational rewrites (with `unroll_to_axioms()` re-verifying every step on a fresh bare-axiom-only kernel), Horn conditional rules (`certify_by_conditional()`), and Skolem-isolated structural induction (`certify_by_induction()`). Zero hallucinated math is possible.
2. **Proof-Producing E-Graph (`living_theorem/egraph.py`):** Nieuwenhuis–Oliveras timestamped congruence closure with cortical rule scheduling — collapses associative-commutative explosion via Union-Find and solves deep uphill proofs like **Blake's Consensus Theorem** while still extracting concrete step-by-step proofs checked by the tiny kernel.
3. **LivingGraph Cortex (`living_theorem/cortex.py`):**
   - **Self-Growing Localized Prototypes:** Starts completely empty (`0` prototypes) and sprouts localized receptive fields in 18-D theory-agnostic AST state space, updated via local Three-Factor Dopamine TD(λ) from exact `+1 / -1` verifier feedback (zero backprop).
   - **Sleep Lemma Crystallization, `SEQ` Macro-Tactics, & Retroactive Inter-Reduction:** Compresses verified proofs into reusable 1-step lemmas, mines recurring `SEQ` tactics, and retroactively collapses & deletes older scaffolding lemmas once stronger laws are discovered.
   - **100% Native Interpretability:** Every learned lemma carries exact provenance (`origin`, `born_epoch`, `bare_axiom_steps`, `uses`, `utility`), and `explain_choice()` exposes the exact prototypes voting for any rewrite step.
4. **Wake-Sleep Prover & Critical-Pair Discovery (`living_theorem/prover.py`):** Bidirectional cortical search + Proof-Producing E-Graph + Horn deduction + structural induction + Knuth–Bendix Robinson-MGU critical-pair zero-goal discovery (`discover_from_axioms()`).

---

## Benchmark Results (5 Seeds, 16-Theorem Group Theory Ladder from 3 Bare Axioms)

All provers use the **exact same 450-expansion budget per theorem** and every proof is independently unrolled to bare axioms and verified (`python3 -m benchmarks.run_benchmark`):

| Prover *(5 seeds, 3 bare right-axioms → 16 theorems)* | Solved | Deep (Tiers 3–4) | Total Expansions | Avg Compression | Max Bare-Axiom Proof | Time | RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LivingTheorem (Full)`** *(0 backprop, self-growing)* | **16.0 / 16** | **8.0 / 8** | **218** *(19.1× fewer)* | **8.03×** | **98 steps** | **281 ms** | **5.9 KB** |
| `LivingTheorem (- Active Forget)` | 16.0 / 16 | 8.0 / 8 | 218 | 8.03× | 98 steps | 278 ms | 5.9 KB |
| `LivingTheorem (- Cortical TD)` *(sleep lemmas only)* | 16.0 / 16 | 8.0 / 8 | 214 | 15.51× | 221 steps *(2.3× noisier)* | 195 ms | 1.8 KB |
| `LivingTheorem (- Sleep Lemmas)` *(cortical TD only)* | 8.0 / 16 | 3.0 / 8 | 4,172 | 1.00× | 10 steps | 1,524 ms | 4.4 KB |
| `Gradient MLP-REINFORCE (AdamW, 64-64)` | 8.0 / 16 | 3.0 / 8 | 4,165 | 1.00× | 10 steps | 1,568 ms | 22.5 KB |
| `Flat Bare-Axiom Search` | 8.0 / 16 | 3.0 / 8 | 4,170 | 1.00× | 10 steps | 1,173 ms | 0.4 KB |

- **Primary engine of deep theorem solving:** Without self-growing sleep lemmas, both flat search and `AdamW MLP-REINFORCE` hit an exponential wall at **8/16** (`0` deep Tier-4 proofs beyond 10 steps, **4,170 expansions**). Crystallizing lemmas during sleep solves **16/16 (100%)** in **19.1× fewer expansions** and **5.6× less time**, while cortical TD(λ) keeps the underlying unrolled proofs **2.25× cleaner** (`98` vs. `221` bare steps on `commutator_inv`).

---

## Grand Evaluation: 9 Real Axiomatic & TPTP Systems (102 / 102 Solved!)

Run `python3 train_real_theories.py` to evaluate `LivingTheorem` across **9 real mathematical, computational, inductive, and TPTP benchmark systems** (**102/102 = 100%** vs. **60/102** for Flat Bare-Axiom Search, every single proof verified by the trusted kernel):

| Real Axiomatic / TPTP System | Bare Axioms | LivingTheorem | Flat Search | Expansions | Max Bare Proof | Time | Flagship Proved Theorems |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Group Theory** *(right axioms only)* | 3 | **16 / 16** | 8 / 16 | **206** vs 6,137 | **86** *(in 4)* | 290 ms | `left_inv`, `socks_and_shoes`, `commutator_inv` |
| **Boolean Algebra** *(Huntington/TPTP)* | 10 | **22 / 22** | 11 / 22 | **2,702** vs 7,847 | **721** *(E-Graph)* | 3.5 s | `shannon_split`, `double_not`, **De Morgan 1 & 2**, **Blake's Consensus** |
| **Ring Theory** *(bare ring axioms)* | 7 | **15 / 15** | 6 / 15 | **1,284** vs 6,331 | **67** *(in 3)* | 2.7 s | `x * 0 = 0`, `x * -y = -(x*y)`, **`(-x) * (-y) = x * y`** |
| **SKI Combinatory Logic** *(`S`, `K` only)* | 2 | **11 / 11** | 11 / 11 | **114** vs 125 | **10** | 57 ms | `I`, `KI`, `B` (compose), `M`, `T`, **`C` (`flip`)** |
| **Peano Natural Number Game** *(Induction)* | 4 | **12 / 12** | 6 / 12 | **1,147** vs 4,543 | **48** | 509 ms | `add_assoc`, **`add_comm`**, `mul_distrib_l`, **`mul_comm`**, **`mul_assoc`** |
| **TPTP `GRP002-1`** *(Exp-2 Groups)* | 4 | **5 / 5** | 4 / 5 | **272** vs 769 | **15** *(in 3)* | 514 ms | `x * x = e ⇒ x * y = y * x` (**Abelian!**) |
| **TPTP `RNG001-1`** *(Boolean Rings)* | 8 | **9 / 9** | 4 / 9 | **1,141** vs 3,513 | **54** *(in 4)* | 2.6 s | `x * x = x ⇒ x + x = 0 ∧ x * y = y * x` (**Commutative!**) |
| **TPTP `BOO001-1`** *(Horn Boolean)* | 10 | **7 / 7** | 5 / 7 | **1,666** vs 2,896 | **135** | 1.5 s | **De Morgan 1 & 2** via Horn `comp_unique` |
| **TPTP `LAT001-1`** *(Lattice Theory)* | 6 | **5 / 5** | 5 / 5 | **25** vs 176 | **4** | 12 ms | Idempotence (`x ∨ x = x`, `x ∧ x = x`) from absorption |
| **TOTAL** | — | **102 / 102** | **60 / 102** | **8,557** vs **32,337** | **721** | — | **100% kernel-verified (0 backprop)** |

**Pure Zero-Goal Autonomous Discovery (`prover.discover_from_axioms()`):** Combining Knuth–Bendix Robinson-MGU critical-pair overlaps, size-exhaustive E-Graph exploration, and retroactive sleep inter-reduction from **ONLY bare axioms (0 target goals)**:
- **Group Theory (3 axioms, 0 goals):** Rediscovers **7** named textbook theorems (`cancel_r`, `inv_id`, `left_id`, `double_inv`, `left_inv`, `sandwich_cancel`, `cancel_l`) and retroactively dissolves scaffolding during sleep!
- **Boolean Algebra (10 axioms, 0 goals):** Rediscovers **6** named textbook theorems (`not_zero`, `not_one`, `or_dom`, `and_dom`, `and_idemp`, `or_idemp`) with zero `(0 ∧ x)` clutter!
- **Ring Theory (7 axioms, 0 goals):** Rediscovers **8** named textbook theorems (`add_cancel_r`, `neg_zero`, `double_neg`, **`0 * x = 0`**, `add_id_l`, **`x * 0 = 0`**, `add_inv_l`, `add_cancel_l`) and retroactively dissolves scaffolding during sleep!

---

## Sample Kernel-Verified Proofs Discovered from 3 Bare Axioms

**Left Inverse** (discovered directly from right-axioms alone in 7 bare steps):
```text
Theorem left_inv:  x⁻¹ * x = e
  [origin=goal_proof, epoch=1, compressed_steps=7, bare_axiom_steps=7]
    x⁻¹ * x
  = x⁻¹ * (x * e)                by id_r (←) @ 1
  = x⁻¹ * (x * (x⁻¹ * x⁻¹⁻¹))    by inv_r (←) @ 1.1
  = x⁻¹ * ((x * x⁻¹) * x⁻¹⁻¹)    by assoc (←) @ 1
  = x⁻¹ * (e * x⁻¹⁻¹)            by inv_r (→) @ 1.0
  = (x⁻¹ * e) * x⁻¹⁻¹            by assoc (←) @ root
  = x⁻¹ * x⁻¹⁻¹                  by id_r (→) @ 0
  = e                            by inv_r (→) @ root
```

**Commutator Inverse** (compressed **24.5×** from **98 verified bare-axiom steps** down to **4 readable steps**):
```text
Theorem commutator_inv:  ((x * y) * (x⁻¹ * y⁻¹))⁻¹ = (y * x) * (y⁻¹ * x⁻¹)
  [origin=goal_proof, epoch=18, compressed_steps=4, bare_axiom_steps=98]
    ((x * y) * (x⁻¹ * y⁻¹))⁻¹
  = ((x * y) * (y * x)⁻¹)⁻¹      by socks_and_shoes (←) @ 0.1
  = (y * x)⁻¹⁻¹ * (x * y)⁻¹      by socks_and_shoes (→) @ root
  = (y * x) * (x * y)⁻¹          by double_inv (→) @ 0
  = (y * x) * (y⁻¹ * x⁻¹)        by socks_and_shoes (→) @ 1
```

---

## Repository Structure

```text
living-theorem/
├── demo.py                      # Interactive showcase (curiosity + 16 Group + 6 Peano)
├── train_real_theories.py       # 9-theory grand suite (102 theorems) + zero-goal discovery
├── living_theorem/
│   ├── genome.py                # Compact evolvable DNA rulebook (zero weight matrices)
│   ├── kernel.py                # Tiny 100% sound kernel (equational, Horn, & Skolem induction)
│   ├── egraph.py                # Proof-producing Nieuwenhuis-Oliveras E-Graph + cortical scheduler
│   ├── cortex.py                # LivingGraph cortex (prototypes, TD(lambda), sleep inter-reduction)
│   ├── theories.py              # Group, Boolean, Ring, SKI, Peano, & Natural Number Game
│   ├── tptp.py                  # Classic TPTP benchmarks (GRP002-1, RNG001-1, BOO001-1, LAT001-1)
│   └── prover.py                # Wake-sleep prover, E-Graph, induction, & critical-pair discovery
├── benchmarks/
│   ├── baselines.py             # AdamW MLP-REINFORCE neural tactic baseline
│   └── run_benchmark.py         # 5-seed head-to-head benchmark + ablations
└── tests/
    ├── test_kernel.py           # Soundness tests (equational, Horn, & circular-induction rejection)
    └── test_prover.py           # End-to-end tests across all 9 theories (102 theorems) & discovery
```

## Quickstart

```bash
python3 demo.py                               # Interactive Group Theory & Peano showcase
python3 train_real_theories.py                # Run all 9 axiomatic & TPTP systems (102/102) + discovery
python3 -m unittest discover -s tests -v      # Run all 17 soundness & end-to-end unit tests
python3 -m benchmarks.run_benchmark           # Reproduce the 5-seed Group Theory benchmark
```
