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

1. **Trusted Equational Logic Kernel (`living_theorem/kernel.py`):** Minimal, sound proof checker with only reflexivity, symmetry, transitivity, and substitution-congruence rewrites. Every proof — including multi-layer lemma proofs — can be expanded by `kernel.unroll_to_axioms(thm)` and independently re-verified by a fresh **bare-axiom-only kernel** (zero hallucinated math possible).
2. **LivingGraph Cortex (`living_theorem/cortex.py`):**
   - **Self-Growing Localized Prototypes:** Starts completely empty (`0` prototypes) and sprouts localized receptive fields in 18-D theory-agnostic AST state space, updated via local Three-Factor Dopamine TD(λ) from exact `+1 / -1` verifier feedback (zero backprop).
   - **Sleep Lemma Crystallization & `SEQ` Macro-Tactics:** Compresses verified proofs into alpha-normalized reusable 1-step lemmas and mines recurring multi-step rewrite sequences (`SEQ` chunks).
   - **Active Forgetting:** Decays unused lemmas and enforces a strict library cap (`max_lemmas`) so search branching stays bounded.
   - **100% Native Interpretability:** Every learned lemma carries exact provenance (`origin`, `born_epoch`, `bare_axiom_steps`, `uses`, `utility`), and `explain_choice()` exposes the exact prototypes voting for any rewrite step.
3. **Wake-Sleep Prover & Autonomous Curiosity (`living_theorem/prover.py`):** Bidirectional meet-in-the-middle guided search plus `autonomous_curiosity_discover()` to discover simplifying kernel-verified lemmas without target equations.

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

## Multi-Domain Real Axiom Suite & Zero-Goal Autonomous Discovery

Run `python3 train_real_theories.py` to train `LivingTheorem` across **4 classic axiomatic systems** (63/64 total vs. 37/64 for Flat Bare-Axiom Search, 100% unroll-verified down to bare axioms):

| Real Axiomatic Theory | Bare Axioms | LivingTheorem | Flat Search | Expansions | Max Bare-Axiom Proof | Flagship Proved Theorems |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Group Theory** *(right axioms only)* | 3 | **16 / 16** | 9 / 16 | **200** vs 6,499 | **86 steps** *(in 3)* | `left_inv`, `socks_and_shoes`, `commutator_inv` |
| **Boolean Algebra** *(Huntington/TPTP)* | 10 | **21 / 22** | 11 / 22 | **1,682** vs 8,397 | **144 steps** *(in 2)* | `or_idemp`, `shannon_split`, `double_not`, **De Morgan 1 & 2**, Triple De Morgan *(misses Blake's Consensus)* |
| **Ring Theory** *(bare ring axioms)* | 7 | **15 / 15** | 6 / 15 | **1,283** vs 6,780 | **79 steps** *(in 3)* | `x * 0 = 0`, `x * -y = -(x*y)`, **`(-x) * (-y) = x * y`**, signed distributivity |
| **SKI Combinatory Logic** *(`S`, `K` only)* | 2 | **11 / 11** | 11 / 11 | 96 vs 70 | **10 steps** | `I`, `KI`, `B` (compose), `M` (self-app), `T`, **`C` (`flip`)** |

**Pure Zero-Goal Autonomous Discovery (`prover.discover_from_axioms()`):** Given **ONLY bare axioms and ZERO target theorems**, multi-generation wake-sleep exploration independently rediscovers:
- **Group Theory (3 axioms, 0 goals):** Gen 1 invents bridging laws (`x * e⁻¹ = x`, `e * x⁻¹⁻¹ = x`) → sleeps → Gen 2 autonomously rediscovers **`e⁻¹ = e`**, **`e * x = x`**, **`x⁻¹⁻¹ = x`**, and **`x⁻¹ * x = e`** → Gen 3 discovers **`(x * x)⁻¹ = x⁻¹ * x⁻¹`** (40 bare steps compressed to 3!).
- **Boolean Algebra (10 axioms, 0 goals):** Rediscovers `¬0 = 1`, `¬1 = 0`, `x ∧ x = x`, and `x ∨ x = x` in Gen 1.
- **Ring Theory (7 axioms, 0 goals):** Rediscovers `-0 = 0`, `--x = x`, `0 + x = x`, `-x + x = 0`, and `(x + x) * 0 = x * 0`.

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
├── train_real_theories.py       # Full 4-theory real axiom suite + pure zero-goal discovery
├── living_theorem/
│   ├── genome.py                # Compact evolvable DNA rulebook (zero weight matrices)
│   ├── kernel.py                # Tiny 100% sound equational logic kernel + bare-axiom unroller
│   ├── cortex.py                # Gradient-free LivingGraph cortex (prototypes, TD(lambda), sleep, SEQ)
│   ├── theories.py              # Bare-axiom Group, Boolean Algebra, Ring, SKI, & Peano theories
│   └── prover.py                # Wake-sleep bidirectional prover & multi-gen zero-goal discovery
├── benchmarks/
│   ├── baselines.py             # AdamW MLP-REINFORCE neural tactic baseline
│   └── run_benchmark.py         # 5-seed head-to-head benchmark + ablations
└── tests/
    ├── test_kernel.py           # Soundness tests (rejects forged steps & bad substitutions)
    └── test_prover.py           # End-to-end tests across Group, Ring, Boolean, SKI, Peano, & discovery
```

## Quickstart

```bash
python3 demo.py                               # Interactive Group Theory & Peano showcase
python3 train_real_theories.py                # Train on Group, Boolean, Ring, SKI + zero-goal discovery
python3 -m unittest discover -s tests -v      # Run all 13 kernel soundness & prover unit tests
python3 -m benchmarks.run_benchmark           # Reproduce the 5-seed benchmark table
```
