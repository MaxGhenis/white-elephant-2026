# White Elephant 2026

Interactive explorable, 378 recorded LLM games, and working paper: **https://maxghenis.com/white-elephant/** (paper page: **https://maxghenis.com/white-elephant/paper/**).

## Key findings

- **Simple thresholds are hard to beat, and EB-OPT wins head-to-head against strict Casselman:** Across 500 out-of-sample 8-player economies per consensus regime (`bayesian_strategies.py`), canonical `EB-OPT` (`make_eb_opt_policy`) beats Ben Casselman's strict-`>` mean-threshold rule head-to-head by **+\$0.70** ($\alpha=0.25$), **+\$0.97** ($\alpha=0.50$), and **+\$2.35** ($\alpha=0.75$), and edges out a fixed \$30 prior at high consensus (**+\$0.37 [+\$0.06, +\$0.68]**) via 3rd-steal freeze-locking.
- **Cross-paper benchmark with standard errors (`benchmark_literature.py`):** Across six environments modeled on Ghosh & Mahdian (2010), Ghenis (2013), Casselman (2014), and Quigley (2026) with fixed seeds (`202601`–`202606`), `EB-OPT (Known Mean μ₀)` achieves the best average non-oracle rank (**3.00** vs. 4.50 for Fixed Prior, 5.00 for Ghosh–Mahdian, 5.33 for strict Casselman), while strictly prior-free `EB-OPT (Own-Gift)` averages **4.17** and leads all legal rules in Casselman's $N=15$ multiplicative model (`0.6762 ± 0.0073`).
- **Cross-lab Boss Immunity Tax (`compute_verified_stats.py`):** Permuting eight workplace titles orthogonal to valuations causes both `claude-haiku-5-5` (**+\$4.62 [\$1.06, \$8.57]**, $\beta=-1.80$) and `openai/gpt-6-luna` (**+\$16.31 [\$11.60, \$22.08]**, $\beta=-1.74$) to avoid stealing the VP's top gift; the effect vanishes completely when titles are hidden. However, titles do **not** significantly change the VP seat's final payoff (+\$0.88 Haiku, +\$0.49 Luna vs. the exact same seats without titles).
- **LLM scaling & numeric play:** Across 30 paired numeric-baseline economies, LLMs roughly match simple thresholds (and show freeze-locking when cued in the prompt); 40× pricier `claude-opus-5-5` adds +\$0.12 [-\$0.21, +\$0.55] overall over `claude-haiku-5-5`.
- **2013 R code audit (`audit_2013.py`):** Fixing transposed `RankMap()` and stale `is.stealable` flags in `white_elephant.R` reveals a +50.1 pp favorite-gift advantage for Seat 6.

## Reproducing results & building the paper

```bash
# 1. Re-run canonical EB-OPT evaluation (30 economies + 500 OOS economies/regime)
python3 bayesian_strategies.py

# 2. Re-run 6-environment cross-paper benchmark (deterministic seeds, SEs)
python3 benchmark_literature.py

# 3. Recompute all economy-clustered CIs from recorded LLM checkpoints
python3 compute_verified_stats.py

# 4. Rebuild web/data.js (unified export)
python3 export_web_data.py

# 5. Render Quarto paper -> HTML, pdflatex PDF, and verified arXiv tarball (paper/out/)
./paper/build_paper.sh
```
