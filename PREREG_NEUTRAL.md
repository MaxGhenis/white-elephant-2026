# Neutral-prompt rerun: plan written before any call (24 December 2026)

## Why
The original party prompt told players to weigh "social awkwardness, fairness, and not coming across as ruthless", said they like their coworkers, asked them to play "like a real human coworker", said they were "aware of" everyone's titles, and labelled the VP "skip-level boss". Any of these could produce the VP result.

## Question
When nothing in the prompt mentions social pressure, does Haiku 5.5 or GPT-6 Luna steal its best available gift less often because the holder is the VP?

## Test 1 (decides the headline): same decision, different holder
- 300 decision states, each from a different fresh game (seed 20261224), played by a rule-based bot so that no model shaped them. A state qualifies if the best stealable gift is worth more than $30 to the player and no other stealable gift ties it, and at least two other players hold no gift.
- Each state is asked three times. The best gift's holder is a mid-level colleague, the VP, or the Summer Intern. The holder trades titles with a player who hasn't moved yet, wherever titles appear; nothing else in the request changes. So the test compares the VP holding the gift with a mid-level colleague holding it while the VP waits to play.
- The deciding player always holds a middle title. The test covers rounds 2 to 6 with a best gift worth more than $30, and we claim nothing beyond that.
- Three prompts: **neutral** (no goal, no social wording), **goal** (neutral plus "Your goal is to finish the exchange with a gift that has a high dollar value to you"), and **original** (the published prompt, unchanged).
- Haiku 5.5 and GPT-6 Luna, same settings as before. 300 x 3 x 3 x 2 = 5,400 answers, in random order.
- **Measure:** share of answers that steal the best gift, VP holder minus mid-level holder, averaged over the same states.

## Verdict, for each model, from the neutral prompt (97.5% intervals because there are two models)
- **Still there:** the interval is entirely below zero. We can't show the drop is smaller than under the original prompt, and we don't claim it is the same size.
- **Still there, smaller:** entirely below zero, and the drop is smaller than under the original prompt (interval for the difference excludes zero).
- **Too few steals to tell:** the interval includes zero, and the steal rate with a mid-level holder is under 20%.
- **No large drop:** otherwise, the interval includes zero and rules out a drop of 10 points or more. A smaller drop is still possible, so we never write "gone" or "no effect".
- **Unclear:** otherwise, the interval includes zero and can't rule out a 10-point drop.
- **Reversed:** entirely above zero.

If the original prompt's own 97.5% interval isn't entirely below zero, we draw no verdict for that model and say that the published result didn't replicate here. Every verdict is reported with both drops, their intervals and the steal rates. The headline names each model's verdict; "both models" only if both get the same one.

With 300 states we detect a 15-point drop at least 98% of the time and a 10-point drop about 74-99% of the time, but a 5-point drop only about 22-68% of the time, depending on the steal rate.

**Seniority:** we call a drop deference to seniority only if the 95% interval for VP minus intern is also entirely below zero under the neutral prompt.

Secondary, not used for the verdict: intern minus mid-level, any steal instead of the best gift, and the goal prompt.

## Test 2 (full games, supporting)
The 30 original games (same values, order and random titles), for both models: neutral with titles, neutral without titles, goal with titles. 180 games. Analysed with the original `cluster_boss_tax`, unchanged. In the games without titles the same seats are tested as if they had titles, which should show nothing. Thirty games can miss a moderate effect, so these don't decide the verdict.

## What this can't remove
Titles have to be visible for the test to work, so a model can still guess that rank is being studied. A cold reader shown the neutral prompt guessed it. The neutral prompt removes every instruction and hint about how to treat rank, not the titles themselves.

## Rules
- Two test decisions and two test games of each kind run first, to check format and cost only, and are kept out of the results.
- An answer that isn't a legal move is asked again up to twice, then counted as invalid and left out. Counts are reported by model, prompt and holder. We also score invalid answers both ways (VP-holder as steal and mid-level as no steal, then the reverse); if either changes the verdict, it is "unclear". In games it opens a gift.
- Spending stops at $4.50, tests and retries included. If that stops a stage early, we report what ran and draw no verdict from Test 1 unless every state is complete.
- Every result is reported, whichever way it goes. No prompt, state or rule changes after the first real answer.
