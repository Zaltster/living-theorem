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
- **Theory-agnostic verification:** Also solves **6/6** Peano Addition theorems (`build_peano_theory()`) from bare Peano axioms with 100% bare-axiom unroll verification.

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
├── demo.py                      # End-to-end interactive CLI showcase (curiosity + 16 Group + 6 Peano)
├── living_theorem/
│   ├── genome.py                # Compact evolvable DNA rulebook (zero weight matrices)
│   ├── kernel.py                # Tiny 100% sound equational logic kernel + bare-axiom unroller
│   ├── cortex.py                # Gradient-free LivingGraph cortex (prototypes, TD(lambda), sleep, SEQ)
│   ├── theories.py              # Bare-axiom Group Theory (3 axioms, 16 goals) & Peano Addition
│   └── prover.py                # Wake-sleep bidirectional prover & autonomous curiosity discovery
├── benchmarks/
│   ├── baselines.py             # AdamW MLP-REINFORCE neural tactic baseline
│   └── run_benchmark.py         # 5-seed head-to-head benchmark + ablations
└── tests/
    ├── test_kernel.py           # Soundness tests (rejects forged steps & bad substitutions)
    └── test_prover.py           # End-to-end Group Theory, Peano, curiosity, & active forgetting tests
```

## Quickstart

```bash
python3 demo.py                               # Watch LivingTheorem grow Group Theory from 3 bare axioms
python3 -m unittest discover -s tests -v      # Run all 9 kernel soundness & prover unit tests (0.5s)
python3 -m benchmarks.run_benchmark           # Reproduce the 5-seed benchmark table
```
