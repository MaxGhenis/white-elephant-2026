# How to go on after a restart
1. If a run is alive (`pgrep -fl "neutral_rerun.py run"`), wait. The lock file stops a second copy.
2. Otherwise: export ANTHROPIC_API_KEY and OPENROUTER_API_KEY with agent-secret, then `caffeinate -i python3 neutral_rerun.py run --stage all --cap 4.50`. Saved answers in study_neutral/swap.jsonl and games.jsonl are skipped; ledger.jsonl carries the spending count. An unfinished game restarts from its first move (about $0.005 each).
3. When run.log's last line says "errors 0" (5,400 swap rows, 180 games): `python3 neutral_rerun.py analyze`, then `python3 verify_neutral.py`, compare, then show Max and tell the Chief of staff.
Do not change prompts, states or rules.
