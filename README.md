# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mietrea519-cyber/undervisited-radar-01/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mietrea519-cyber/undervisited-radar-01/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that ranks undervisited Roblox games by their chance of
passing 100,000 visits in the next 30 days. Built for the [Undervisited Radar
bounty on make.fun](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

`main.ts` (Node 22, stdlib only) reads one JSON snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

1. **Breakout probability per game.** A logistic model over growth features
   scores every eligible game (visits < 25,000). The key feature is a
   Bayesian-shrunk log-linear growth slope: short histories (1–3 days) are
   shrunk hard toward the mean slope, because a two-day launch spike usually
   fades. Level vs. the visits still needed, favorites ratio, session length,
   age, history length and series smoothness are the other signals.
   One-day spikes are excluded outright — in the practice data a game whose
   last-3-day max exceeds 2.5× its last-5-day median never breaks out.
2. **Week climate gate.** The median, over established games, of (mean daily
   visits last 7 days) / (mean daily visits first 7 days) measures the
   week's climate. In the practice data every no-breakout week sits below
   0.93 and every breakout week above 0.96. Below 0.945 the program outputs
   an empty list — the only way to pass a week where nothing breaks out.
3. **List length.** Games are ranked by predicted probability and the list
   length (0–10) with the highest exact expected checker score is chosen.
   The expectation is computed exactly (subset enumeration over the top
   picks plus a Poisson-binomial distribution for the rest), so the program
   is fully deterministic: two runs write identical bytes. No randomness,
   no network, no clock.

## Practice results

Checked with the kit's checker on all 13 public examples
(`node examples/reference/checker/pack/main.ts`): **92/100 points**
(ex1 4/4; p02–p12 8/8 each; p01 fails — one of its two breakouts is a
flat late-riser with no signal in the snapshot). Runtime ~0.2 s per case,
well under the 2 s cap.

## Run locally

```sh
node main.ts path/to/snapshot.in   # writes <id>.out to $MAKEFUN_OUTPUT_DIR or /output
```

## License

0BSD — see [LICENSE](LICENSE).
