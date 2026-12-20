# How Fair Is White Elephant? Thirteen Years Later—Bugs, Bots, LLMs, and a New Strategy

*Max Ghenis · December 20, 2026*  
*Interactive app, live Monte Carlo lab, and all 378 recorded LLM games: [white-elephant-2026-ten.vercel.app](https://white-elephant-2026-ten.vercel.app)*

---

Thirteen years ago, on Christmas Eve 2013, I published my very first post on *analyze stuff*: [How fair is White Elephant?](https://www.r-bloggers.com/2013/12/how-fair-is-white-elephant/). I wrote an R discrete-event simulator (`white_elephant.R`), ran 200,000 games, and shipped interactive Google Sheets charts (plus raw data on Google Fusion Tables—RIP). A year later, Ben Casselman cited and extended the model for [FiveThirtyEight's Yankee Swap game-theory piece](https://github.com/BenCasselman/YankeeSwap), pitting my naive coin-flip steal rule against seven smarter heuristics including his now-famous "steal if it beats the average opened gift" rule.

This holiday season I went back to redo the whole project with 2026 tools—and stumbled onto **three bugs in my own 2013 R code**, a **\$4.62–\$16.31 "Boss Immunity Tax"** across Claude and OpenAI agents where the VP finishes dead last, a surprising reason **Claude Opus 5.5 still loses to a 1-line average**, and a new **15-line Empirical-Bayes strategy (EB-OPT)** that beats every published non-oracle rule in realistic parties.

You can explore every chart, run live in-browser simulations, and replay all **378 recorded LLM games** (with a circular living-room table, studio gift images, editorial portraits, a live valuation heatmap, and a hidden "Raw Prompt" inspector) at **[white-elephant-2026-ten.vercel.app](https://white-elephant-2026-ten.vercel.app)**.

---

## 1. Three bugs hiding in my 2013 R code

Reading [`white_elephant.R`](https://github.com/analyzestuff/posts/blob/master/white_elephant/white_elephant.R) with fresh eyes turned up three sneaky bugs:

1. **A transposed `RankMap()`:** In R, `apply(U, 1, function(x) rank(-x))` returns the *transpose* (gifts × players). Binding `melt()` without `t()` matched player $p$'s gift $g$ to *player $g$'s rank of gift $p$*. That single missing `t()` created the 2013 post's "unexpected" finding that the final player was slightly *more* likely to get their least-favorite gift.
2. **Stale `is.stealable` on every round reset:** `Play()` cleared `stolen.this.round := F` at the start of a new round, but didn't recompute `is.stealable` until *after* `ChooseGift()` ran—freezing prior-round steals for every incoming player's first move.
3. **Swapped `run` labels:** `sort(rep(seq(n.players), n.runs))` swapped arguments, which is why the 2013 post's printed table ended at `run = 20` instead of `10000`.

Re-running the exact 2013 $N=6$ setup (10,000 games, $\alpha = 0.5$) with those two gameplay/reporting bugs fixed flips the headline dramatically: Seat 6 doesn't have a +2.1 percentage-point edge on getting their #1 favorite gift—they actually get their **#1 favorite 70.0% of the time (+50.1 pp vs. Seats 1–5)** and their worst gift only **2.9%**.

And my 2013 hunch about the popular **Player 1 final turn** house rule was 100% vindicated: under Casselman's mean rule, giving Seat 1 a final swap rockets Seat 1 from worst (`0.4936`) to #1 (`0.6990`, **0.00% worst gift**) while **crushing Seat 2 to `0.4846`** (18.8% worst gift—worse than Seat 1 had it before!).

---

## 2. Putting LLM agents around the White Elephant table (378 games, 3 labs)

What happens if you replace stylized math bots with actual LLM agents?

I started with an 8-player office-party pilot using real ~\$30 gifts (*AeroPress + local beans, Heated Sherpa Blanket, Brightland Olive Oil, Yeti Tumbler, \$30 Visa Gift Card, Trader Joe's Snack Tower, Concrete S'mores Fire Pit, and a Nicolas Cage Reversible Sequin Pillow*) across `gemini-4-helium` and `claude-haiku-5-5` (you can watch Maya, VP Rachel, new-dad Devon, and intern Sam trash-talk around the circular table in the Replay Theater).

Then I asked `claude-fable-5-2` and `openai/gpt-6.3-astra` to brutally review the pilot design. Both nailed the exact same confounds—8 games was inside sampling noise, one gift matrix isn't enough, and switching from abstract numbers to an office party bundled social framing, gift names, hierarchy, and cheap talk together.

So I built a clean, unbundled **30-economy experiment** ($N=8$, $\sigma=3$; 15 low-consensus taste markets $\alpha=0.25$ and 15 high-consensus musical-chairs economies $\alpha=0.75$), with identical priors across all conditions and `private_thought` placed *before* `action` in JSON. Running all 180 games on `claude-haiku-5-5` cost just **\$0.96**. I then added a **60-game mirrored 4v4 arena vs. Casselman** (\$0.17), a **30-economy scaling run on `claude-opus-5-5`** (\$4.65), and a **60-game cross-lab replication on `openai/gpt-6-luna`** (\$0.23).

### Surprise #1: The Boss Immunity Tax—where the VP finishes dead last in *both* labs

In the `social_hierarchy` condition, 8 workplace titles (*VP of Operations (skip-level boss)* down to *Summer Intern*) were **randomly permuted across seats independently of the utility matrix $U$**. Controlling for exact dollar value, prior steals, remaining boxes, and seat:

- **Claude Haiku 5.5:** `victim_is_VP` $\beta = -1.80$ ($p = 0.0011$) → a **+\$4.62 Boss Immunity Tax**. Coworkers cited titles before deciding on 30% of turns and stole from the VP on only **17.2%** of exposed turns (lowest of all 8 roles) vs. **29.5%** for the Summer Intern. Yet the VP finished **dead last (\$32.61)** while the aggressive Intern (80.8% steal rate) walked away with **\$36.15**.
- **OpenAI GPT-6 Luna:** `victim_is_VP` $\beta = -1.74$ ($p < 0.0001$) → a **+\$16.31 Boss Immunity Tax**! Titles were cited on **69.9%** of turns, coworkers spared the VP (**8.8%** stolen), *and* the VP roleplayed benevolent executive restraint (stealing on only **26.7%** of turns vs. 62–67% for PMs/Analysts/Data Scientists)—so the VP finished **dead last again (\$31.89)**.

### Surprise #2: Opus 5.5 discovers freeze-locking, yet still loses to a 1-line average

Paying 40× more for `claude-opus-5-5` (\$4/\$20 vs. Haiku's \$0.10/\$0.50) moved overall utility by just **+\$0.12** [95% CI: -\$0.21, +\$0.55] (\$34.43 vs. \$34.31)—still slightly behind Casselman's 1-line empirical average (\$34.76).

Logit diagnostics explained why:
- **Every model discovered 3rd-steal freeze-locking**—and Opus 5.5 valued locking a gift on steal #3 at **+\$4.76** ($p=0.0005$), 2.5× Haiku's +\$1.92 (helping Opus significantly beat Haiku by **+\$0.44** in high-consensus economies).
- **Yet *zero* models empirically updated their threshold from opened gifts!** Across Haiku 5.5 (`+0.020`), Opus 5.5 (`-0.021`), and GPT-6 Luna (`-0.091`), the adaptation slope on `mean(opened)` was statistically indistinguishable from zero (vs. `1.00` for Casselman). All three clung rigidly to the prompt's *"average ~\$30"* prior even when a high-consensus table was full of duds.

---

## 3. A better Bayesian strategy—and why 16 years of papers disagreed

Looking closely at Casselman's heuristic revealed a subtle flaw: on **Round 2** (when only 1 gift is open), `mean(opened)` equals Gift 1's value, so `best >= mean(opened)` **forces Seat 2 to steal Gift 1 even if it's worth \$0**.

Combining four clean fixes yields **EB-OPT (Empirical-Bayes Option-Value + Smart Freeze-Lock)**:
1. **Empirical-Bayes shrinkage:** $\hat{\mu}_k = \frac{1.5\mu_0 + k\bar{u}_k}{1.5 + k}$ (fixes Round 2 immediately while adapting smoothly to dud/Ferrari parties).
2. **Option-value threshold:** $\tau_k = \hat{\mu}_k - 0.28\,\hat{\sigma}_k f$ (steal slightly below $\hat{\mu}_k$ early while mystery boxes remain, since opening risks getting stuck with an unstealable dud; converge to $\hat{\mu}_k$ on the final box).
3. **Smart freeze-locking:** Give a $+0.25\hat{\sigma}_k$ bonus for freezing an *above-mean* gift on its final steal, and penalize locking mediocre gifts early.
4. **Finite-cap awareness:** Turn off freeze/heat adjustments when a variant has unlimited steals.

Testing EB-OPT in a unified cross-paper benchmark replicating the exact rules of **Ghosh & Mahdian (2010)**, **Ghenis (2013)**, **Casselman (2014)**, and **Quigley (2026)** (`arXiv:2604.05219`) showed why the literature spent 16 years arguing:
- **Ghosh–Mahdian** wins #1 only under pure common values ($\alpha=1$) and drops to #5–6 with mixed tastes.
- **Quigley (2026)** simulated $N=29$ with **unlimited steals** ($\sigma=\infty$), which eliminates freeze-locking entirely.
- Under realistic finite steals ($\sigma=3$), **EB-OPT finishes #1 in Ghenis (2013)**, **#1 non-oracle inside Casselman's own multiplicative $N=15$ model**, **#2 behind exact equilibrium in Ghosh–Mahdian (2010)**, **#1 overall in Quigley Polarized**, and **#1 on all 30 Study v2 economies**—beating Max 2013, Ghosh–Mahdian, Casselman, Haiku 5.5, GPT-6 Luna, and Opus 5.5.

---

*Try EB-OPT yourself in the live Monte Carlo lab, play an 8-player office round, or scrub through all 378 recorded LLM games at [white-elephant-2026-ten.vercel.app](https://white-elephant-2026-ten.vercel.app). All empirical figures stamped as of December 19–20, 2026.*
