# White Elephant 2026

Interactive explorable, 378 recorded LLM games, and working paper: **https://maxghenis.com/white-elephant/** (paper page: **https://maxghenis.com/white-elephant/paper/**).

## Key findings

- **A fixed threshold at the known mean is hard to beat, and freeze-locking adds a modest high-consensus edge:** Across 5,000 out-of-sample 8-player economies per consensus regime (10,000 mirrored 4v4 games per cell; `bayesian_strategies.py`), plain `Fixed $30` beats strict-`>` Casselman by **+\$0.59 / +\$1.18 / +\$2.07**, while `Fixed $30 + Freeze` beats plain `Fixed $30` by **+\$0.15 ± \$0.04** ($\alpha=0.50$) and **+\$0.35 ± \$0.04** ($\alpha=0.75$). Full `EB-OPT` beats strict Casselman by **+\$0.54 / +\$1.18 / +\$2.17** and beats `Fixed $30` at high consensus by **+\$0.12 ± \$0.05** (freeze-lock contribution **+\$0.17 ± \$0.03**).
- **Harmonized cross-paper benchmark (`benchmark_literature.py`):** Across 27,000 simulated games in six environments modeled on Ghosh & Mahdian (FUN 2010), Ghenis (2013), Casselman (2014), and Quigley (2026) with fixed seeds and game-clustered SEs, `Fixed Prior (μ₀)` (avg rank **3.00 [2.67, 4.00]**) and `EB-OPT (μ₀)` (**3.67 [2.83, 4.50]**) sit at the top among legal rules with overlapping CIs; top-two legal gaps within each environment are within ~1.5 clustered SE.
- **Cross-lab Boss Immunity Tax (`compute_verified_stats.py`):** Under randomly assigned workplace titles, both `claude-haiku-5-5` (**+\$4.62 [\$1.06, \$8.57]**, economy-clustered $p = 0.029$) and `openai/gpt-6-luna` (**+\$16.31 [\$11.60, \$22.08]**, $p < 0.0001$) exhibit a strong conditional hurdle against stealing the VP's top gift, with no detectable shift in the VP's final payoff (+\$0.88 Haiku, +\$0.49 Luna).
- **LLM numeric play & scaling:** Across 30 paired numeric-baseline economies, LLMs roughly match simple thresholds (and freeze-lock when prompted to consider it); ~29× higher actual spend on `claude-opus-5-5` (40× per-token price) adds +\$0.12 [-\$0.21, +\$0.55] overall ($p = 0.53$) over `claude-haiku-5-5`.
- **2013 R code audit (`audit_2013.py`):** Separating the transposed `RankMap()` reporting bug from stale `is.stealable` flags decomposes Seat 6's favorite-gift advantage from **+2.05 pp** → **+26.43 pp** → **+50.12 pp**.

## Reproducing results & building the paper

All scripts use relative paths (`Path(__file__).resolve().parent`) and require Python 3.11+, `numpy`, `scipy`, and Quarto (for paper builds):

```bash
# 1. Re-run canonical EB-OPT evaluation (30 economies + 5,000 OOS economies/regime + ablations)
python3 bayesian_strategies.py

# 2. Re-run 27,000-game cross-paper benchmark (deterministic seeds, game-clustered SEs)
python3 benchmark_literature.py

# 3. Recompute economy-clustered CR1 sandwich SEs & bootstrap CIs from recorded LLM checkpoints
python3 compute_verified_stats.py

# 4. Rebuild web/data.js (unified export for all 378 recorded games & tables)
python3 export_web_data.py

# 5. Render Quarto paper -> HTML, pdflatex PDF, and verified arXiv tarball (paper/out/)
./paper/build_paper.sh
```
