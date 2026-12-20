# White Elephant 2026: 13-Year Audit, EB-OPT Strategy & Multi-Lab LLM Study

Live interactive app & 378 recorded LLM game replays: **https://white-elephant-2026-ten.vercel.app**

A 13-year sequel to Max Ghenis's December 2013 *analyze stuff* post ([How fair is White Elephant?](https://www.r-bloggers.com/2013/12/how-fair-is-white-elephant/)), combining:
- **2013 R code audit** ([audit_2013.py](audit_2013.py)): reproduces and fixes 3 bugs in `white_elephant.R` (transposed `RankMap()`, stale `is.stealable` on round resets, swapped `run` labels).
- **Empirical-Bayes Option-Value strategy (`EB-OPT`)** ([bayesian_strategies.py](bayesian_strategies.py)): fixes Casselman's Round-2 degeneracy and LLMs' rigid-prior anchoring; #1 across all 30 Study v2 economies and #1 non-oracle across realistic finite-steal literature environments.
- **Unified cross-paper benchmark** ([benchmark_literature.py](benchmark_literature.py)): replicates exact valuation models and rules of Ghosh & Mahdian (2010), Ghenis (2013), Casselman / FiveThirtyEight (2014), and Quigley (2026, `arXiv:2604.05219`).
- **378-game multi-lab LLM study** ([study_v2.py](study_v2.py), [run_mixed_arena.py](run_mixed_arena.py), [run_opus_scaling.py](run_opus_scaling.py), [run_luna_crosslab.py](run_luna_crosslab.py)): unbundled 30-economy factorial on `claude-haiku-5-5` (180 games, \$0.96), 4v4 mirrored arena vs. Casselman (60 games, \$0.17), `claude-opus-5-5` intelligence scaling (30 games, \$4.65), `openai/gpt-6-luna` cross-lab replication (60 games, \$0.23), and 48 real-gift office-party pilot games (`gemini-4-helium` & `claude-haiku-5-5`).
- **Static interactive web app** ([web/](web/)): circular living-room Replay Theater with Nano Banana studio gift photos & persona avatars, live bidirectional valuation matrix, verbatim Raw Prompt inspector, Live Monte Carlo Lab, and playable 8-player game.
- **Drafts**: arXiv LaTeX preprint ([paper/white_elephant_2026.tex](paper/white_elephant_2026.tex)) and companion blog post ([paper/blog_post_2026.md](paper/blog_post_2026.md)).
