"""Compact evolvable DNA (`Genome`) governing LivingTheorem's growth, search, and sleep."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Genome:
    """DNA rulebook for self-growing, gradient-free theorem discovery & library compression.

    No dense weight matrices are stored in the Genome — only local plasticity, curiosity,
    sleep-compression, and active-forgetting rules.
    """

    # Cortical prototype manifold (structural state -> rule value guidance, zero backprop)
    max_prototypes: int = 256
    vigilance_d2: float = 0.22
    rbf_beta: float = 3.5
    top_k: int = 8
    td_lr: float = 0.35
    td_gamma: float = 0.94
    td_lambda: float = 0.75

    # Search & curiosity
    max_term_size: int = 21          # Bounding term explosion during equational search
    beam_width: int = 24             # Active frontier size in guided proof search
    max_search_steps: int = 450      # Step budget per theorem attempt
    curiosity_weight: float = 0.25   # Bonus for structurally simple/novel intermediate states

    # Sleep consolidation: lemma abstraction, SEQ macro-tactics, & active forgetting
    max_lemmas: int = 16             # Strict cap on active library lemmas (prevents branching explosion!)
    max_lemma_size: int = 11         # Only crystallize compact, reusable lemmas
    min_compression_gain: int = 2    # Minimum primitive steps saved to promote a lemma
    max_macro_tactics: int = 8       # Cap on recurring multi-step SEQ macro-tactics
    utility_decay: float = 0.92      # Active forgetting decay during sleep
    use_sleep_lemmas: bool = True    # Ablation flag: crystallize verified lemmas during sleep
    use_active_forgetting: bool = True  # Ablation flag: prune redundant/low-utility lemmas
    use_macro_tactics: bool = True   # Ablation flag: compress recurring proof SEQ chunks
    use_cortical_guidance: bool = True  # Ablation flag: gradient-free prototype TD(lambda) guidance
    use_egraph: bool = True          # Ablation flag: proof-producing E-Graph equality saturation
    use_inter_reduction: bool = True  # Ablation flag: retroactive Knuth-Bendix sleep inter-reduction
    use_premise_selection: bool = True  # Ablation flag: symbol-indexed premise selection for Mega-Theories
    use_auto_conjecture: bool = True    # Ablation flag: Boyer-Moore/HipSpec inductive lemma conjecturing
    use_superposition: bool = True      # Ablation flag: Stage 3 LPO Given-Clause Superposition fallback
