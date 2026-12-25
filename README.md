# How fair is White Elephant?

AI agents play 558 games of White Elephant. Watch them, play a round yourself, and read the results at **[maxghenis.com/white-elephant](https://maxghenis.com/white-elephant/)** ([working paper](https://maxghenis.com/white-elephant/paper/)).

## Findings

- **The last player gains most.** Under a neutral prompt, the last of eight players finishes with a gift worth $16.70 more to them than the first player's when Claude Haiku 5.5 plays every seat (95% CI: $10.70 to $22.70), and $16.32 more with GPT-6 Luna ($10.69 to $21.94).
- **With a neutral prompt, agents steal from the vice president too.** Across 300 decisions where the best gift is worth more than $30 to the player, Haiku takes the best gift 99.7% of the time from a vice president and from a mid-level colleague. Luna takes it 99.3% and 98.3% of the time.
- **A social prompt changes that.** When the prompt asks players to weigh "social awkwardness, fairness, and not coming across as ruthless" and calls the vice president a "skip-level boss", Haiku takes the vice president's gift 64.3% of the time against 90.0% for a mid-level colleague, and Luna 22.3% against 64.7%.
- **One rule matches the models.** Stealing whenever the best gift beats the $30 average reproduces 95% of Haiku's choices and 97% of Luna's. In 27,000 simulated games modeled on four earlier studies, it ranks ahead of those studies' own strategies and about level with EB-OPT, a more complex rule we wrote.
- **The 2013 simulation understated the last player's edge.** It found that the last player does best, but with two bugs fixed, the last of six players gets their favorite gift 70% of the time, against 20% for the others.

## Where things are

| Path | Contents |
|:---|:---|
| `neutral_prompts.py` | The neutral prompt and its goal version |
| `neutral_rerun.py`, `PREREG_NEUTRAL.md` | The paired title test and neutral games, with the plan written before the first call |
| `study_neutral/` | Every answer, game and result from those tests |
| `neutral_facts.py`, `seat_check.py`, `verify_neutral.py`, `check_neutral.py` | Turn-order, title-seat and rule comparisons, a second computation of the title test, and offline checks |
| `study_v2.py`, `run_*.py`, `study_v2/` | The maximize-prompt and social-prompt games |
| `run_pilot.py`, `pilot_results*.json` | The games with named coworkers and real gifts |
| `bayesian_strategies.py`, `benchmark_literature.py` | Rule comparisons and the four-study benchmark |
| `robustness.py`, `marginal_check.py` | The benchmark with fresh random draws, Casselman's rule with ties, and close calls by title |
| `audit_2013.py` | The 2013 simulation with and without its bugs |
| `paper/`, `web/` | The working paper and the site |

The plan and the data files call the social prompt "original".

## Reproduce

Analysis needs Python 3.11 or later with `requirements.txt`, Node.js, and Quarto with `pdflatex` for the paper. Playing new games also needs `httpx` and API keys.

```bash
uv venv && source .venv/bin/activate && uv pip install -r requirements.txt
python3 neutral_rerun.py analyze      # title test and full-game regressions
python3 verify_neutral.py             # second computation of the title test
python3 neutral_facts.py              # turn order, titles and the $30 rule
python3 bayesian_strategies.py        # rule comparisons
python3 benchmark_literature.py       # four-study benchmark
python3 robustness.py ties && python3 robustness.py seeds
python3 audit_2013.py                 # 2013 simulation
python3 export_transcripts.py && python3 export_web_data.py
./paper/build_paper.sh
python3 verify_repo.py
```
