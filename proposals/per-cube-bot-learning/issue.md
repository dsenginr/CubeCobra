**Title:** Proposal: opt-in per-cube draft bots that learn from human picks

### Problem

Draft bots pick with one global model, and the draft head only sees the bot's current pool. It has no information about which cube is being drafted. For cubes whose card values differ a lot from the site average (unusual archetypes, power level, custom synergies), the bots keep making picks the cube's regular drafters see as clearly wrong, even after the cube has been drafted 100+ times. All of those completed drafts already contain the signal needed to fix this; it just isn't used.

**Example: pre-modern set cubes.** Cubes limited to older sets (roughly 4th Edition / Ice Age through Scourge) are a clear case:

- **Different power level.** Most of the training data comes from cubes full of modern-era cards, where creatures, removal and card advantage are far more efficient. A card that is filler next to modern staples can be a premium pick when the whole card pool comes from that era, and the reverse. The bots apply the site-wide valuation anyway.
- **Little data on many of the cards.** Plenty of pre-modern cards rarely appear in other cubes, so the model has seen few picks of them and its scores for them are weak guesses.
- **Different archetypes.** The strategies that work in these environments, and the cards that make them work, aren't the ones the model learned from typical cubes. Because the draft head can't see the cube, it can't learn that anything is different.

The result is that bots in pre-modern set cubes regularly pass the cards that regular drafters consider the best picks and take ones they consider weak, and this never improves no matter how often the cube is drafted.

### Proposal

An opt-in cube setting that lets the bots learn a small per-card adjustment for that cube from the human picks in its completed drafts:

- At pick time: `score = model_logit + w(pick) · adjustment[card]`, then the existing softmax over the pack. `w` fades from 1 at the first pick of a pack to 0 at the last, so the adjustment shapes early, quality-driven picks and leaves late, color-driven picks to the model. The global model is unchanged.
- Learning: each human pick is one cross-entropy step on the adjustments, with L2 shrinkage toward 0 and a cap. That's a few lines of arithmetic per pick, with no GPU and no retraining.
- **Live:** adjustments update right after a draft finishes (`draft/finish` and Draftmancer publish), without blocking the response.
- **Backfill:** when enabled, it learns from the cube's existing draft history (replayed with `getDrafterState`).
- Bot picks are never learned from. The owner can choose to learn from all drafters or only themselves / an allowlist, and can reset at any time.
- Adjustments are capped, so a few drafts can only nudge the bots, not take them over.
- Storage: one small JSON per cube (about 500 numbers plus stats), e.g. `botAdjustments/{cubeId}.json` in the data bucket, alongside `seats/{id}.json`.
- `batchpredict` / `predict` take an optional `cubeId`. Without it, behavior is unchanged.
- Owner UI: toggle, source selector, reset, and a stat like "bots match human picks 58% of the time (base model 41%)".

Out of scope: bot deckbuilding, cube recommendations, and bots inside Draftmancer.

### Prototype results

I ran an offline prototype on a 555-card Odyssey block set cube. It used the production model from `cubecobra-public/model/` and 108 drafts (4,860 human picks), replayed with a port of `getDrafterState`. Every human pick matched its reconstructed pack.

Agreement means how often the bot's top choice equals the card the human took. Results are on the **newest 30% of drafts, which were not used for tuning**, with each draft predicted using only earlier drafts (as it would run live):

| Picks | Base model | With learned adjustments |
|---|---|---|
| 1–3 | 36.4% | 49.2% |
| 4–8 | 39.8% | 46.7% |
| 9–15 | 63.5% | 64.5% |
| **All** | **50.2%** | **55.5%** |

Log-loss of the human pick: 1.416 → 1.242. Learning once from the older 70% and then freezing gives 54.6%.

What it learned matches how the format plays:
- **Moved up:** Wild Mongrel, Cephalid Looter, Cephalid Broker, Battle Screech, Werebear, Glory, Wonder, Kirtar's Wrath, Mutilate.
- **Moved down:** Krosan Archer, Aven Flock, Auramancer, Steamclaw, Reckless Charge, Longhorn Firebeast.
- The base model's most repeated miss: it took Auramancer where the drafter took Patrol Hound, six times.

Two design notes from the prototype:
- A plain per-card adjustment without the fade made late picks *worse* (63.5% → 59.2%), because it overrides the model's color reasoning. Fading it over the pack fixed that.
- Separate adjustments per pick phase were worse than the single faded adjustment, because they split the data too thin.

Caveats: this is one cube, and most picks come from one drafter. Before opening any PR I'll repeat the test on several other cubes from the public pick export, to confirm it doesn't hurt typical cubes.

### Proposed PRs (kept small)

1. `draft()` accepts optional per-card adjustments (no behavior change, plus tests).
2. Learning core, storage, live update hooks, backfill, and cube setting (off by default).
3. Owner UI and `cubeId` wiring in the predict endpoints.

### Questions

- S3 object or a DynamoDB table for the adjustments?
- OK to run the per-draft update fire-and-forget in the web process, or should it go through a job/queue?
- General availability vs a beta flag?
- Should Draftmancer-published drafts count toward learning by default?

Happy to adjust the approach before writing anything. I'd rather check it fits than send a large unsolicited PR.
