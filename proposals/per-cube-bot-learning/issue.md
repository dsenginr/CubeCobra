**Title:** Proposal: opt-in per-cube draft bots that learn from human picks

### Problem

Draft bots pick with one global model, and the draft head only sees the bot's current pool. It has no information about which cube is being drafted. For cubes whose card values differ a lot from the site average (unusual archetypes, power level, custom synergies), the bots keep making picks the cube's regular drafters see as clearly wrong, even after the cube has been drafted 100+ times. All of those completed drafts already contain the signal needed to fix this; it just isn't used.

**Example: pre-modern set cubes.** Cubes limited to older sets (roughly 4th Edition / Ice Age through Scourge) are a clear case:

- **Different power level.** Most of the training data comes from cubes full of modern-era cards, where creatures, removal and card advantage are far more efficient. A card that is filler next to modern staples can be a premium pick when the whole card pool comes from that era, and the reverse. The bots apply the site-wide valuation anyway.
- **Little data on many of the cards.** Plenty of pre-modern cards rarely appear in other cubes, so the model has seen few picks of them and its scores for them are weak guesses.
- **Different archetypes.** The strategies that work in these environments, and the cards that make them work, aren't the ones the model learned from typical cubes. Because the draft head can't see the cube, it can't learn that anything is different.

The result is that bots in pre-modern set cubes regularly pass the cards that regular drafters consider the best picks and take ones they consider weak, and this never improves no matter how often the cube is drafted.

### Proposal

An opt-in cube setting that lets the bots learn a small correction for that cube from the human picks in its completed drafts. The correction has two parts:

- **About 15 trait weights per cube**, covering rarity, color fit with the bot's pool, card type, mana value, and set-mechanic tags. Rarity and color fit each get a second weight that scales with pick progress, so they can matter differently early and late in the pack.
- **One per-card adjustment**, faded from full strength at pick 1 to zero at the last pick, for individual cards that are outliers beyond their traits.

```
score(c) = model_logit(c | pool) + θ · traits(c, pool, pick) + w(pick) · adjustment[c]
```

The score then goes through the existing softmax over the pack. The global model is unchanged.

- Learning: each human pick is one cross-entropy step on θ and the adjustments, with L2 shrinkage and a cap. That's a few lines of arithmetic per pick, with no GPU and no retraining.
- **Live:** adjustments update right after a draft finishes (`draft/finish` and Draftmancer publish), without blocking the response.
- **Backfill:** when enabled, it learns from the cube's existing draft history (replayed with `getDrafterState`).
- Bot picks are never learned from. The owner can choose to learn from all drafters or only themselves / an allowlist, and can reset at any time.
- Adjustments are capped, so a few drafts can only nudge the bots, not take them over.
- Storage: one small JSON per cube (trait weights, one number per card, and stats), e.g. `botAdjustments/{cubeId}.json` in the data bucket, alongside `seats/{id}.json`.
- `batchpredict` / `predict` take an optional `cubeId`. Without it, behavior is unchanged.
- Owner UI: toggle, source selector, reset, and a stat like "bots match human picks 58% of the time (base model 41%)".

Out of scope: bot deckbuilding, cube recommendations, and bots inside Draftmancer.

### Prototype results

I ran an offline prototype on a 555-card Odyssey block set cube. It used the production model from `cubecobra-public/model/` and 108 drafts (4,860 human picks), replayed with a port of `getDrafterState`. Every human pick matched its reconstructed pack.

Agreement means how often the bot's top choice equals the card the human took. Results are on the **newest 30% of drafts, which were not used for tuning**, with each draft predicted using only earlier drafts (as it would run live):

| Picks | Base model | Per-card adjustment only | **Proposed (traits + per-card)** |
|---|---|---|---|
| 1–3 | 36.4% | 49.2% | 48.8% |
| 4–8 | 39.8% | 46.7% | 48.7% |
| 9–15 | 63.5% | 64.5% | 70.6% |
| **All** | **50.2%** | **55.5%** | **58.9%** |

- Log-loss of the human pick: 1.416 (base) → 1.242 (per-card only) → 1.102 (proposed).
- Learning once from the older 70% and then freezing gives 59.3%, so the gain doesn't depend on ongoing updates.

**Rare picks.** In this cube, rares are mostly strong only within the set. In packs containing a rare, during picks 1–8, the human took a rare about 22% of the time. The base model did so about 10% of the time, and the proposed model about 22%.

What it learned matches how the format plays:
- **Largest trait effect: color fit** (+2.06, rising further as the pack goes on). Drafters of this set cube stay in their colors much more strictly than the global model expects.
- **Rares:** +0.86 at the start of a pack, fading to about +0.2 by the end.
- **Cards moved up:** Wild Mongrel, Squirrel Nest, Wonder, Glory, the Cephalids, Commander Eesha.
- **Cards moved down:** Krosan Archer, Auramancer, Steamclaw, Reckless Charge, and several artifacts.
- The base model's most repeated miss: it took Auramancer where the drafter took Patrol Hound, six times.

Design notes from the prototype:
- A per-card adjustment that doesn't fade made late picks *worse* (63.5% → 59.2%), because it overrides the model's color reasoning.
- Trait weights alone (no per-card part) overshoot early rares, because they can't tell which rares are good.
- A heavier option, learned per-card "synergy vectors" (8 numbers per card), found real archetypes such as madness and threshold. It was less accurate than the proposal, though, and sensitive to its settings, so it isn't proposed.

Caveats: this is one cube, and most picks come from one drafter. Before opening any PR I'll repeat the test on several other cubes from the public pick export, to confirm it doesn't hurt typical cubes.

### Proposed PRs (kept small)

1. `draft()` accepts an optional score adjustment (no behavior change, plus tests).
2. Learning core, storage, live update hooks, backfill, and cube setting (off by default).
3. Owner UI and `cubeId` wiring in the predict endpoints.

### Questions

- S3 object or a DynamoDB table for the adjustments?
- OK to run the per-draft update fire-and-forget in the web process, or should it go through a job/queue?
- General availability vs a beta flag?
- Should Draftmancer-published drafts count toward learning by default?

Happy to adjust the approach before writing anything. I'd rather check it fits than send a large unsolicited PR.
