# Plan: Per-cube draft bots that learn from human picks

Status: draft · Target repo: CubeCobra (no CubeCobraML changes needed)

## 1. Problem

CubeCobra's draft bots score cards with a single global model. The draft head sees only the bot's current pool. It has no idea which cube is being drafted: the CubeCobraML README notes that cube context was removed from the draft head. For cubes whose card values differ from the site-wide average (unusual archetypes, power level, custom synergies), the bots keep making picks the cube's regular drafters consider wrong, no matter how many times the cube is drafted.

## 2. Goal

Let a cube owner opt in to bots that learn from the human picks made in that cube's completed drafts. The learning should:

- update live, as soon as each draft finishes;
- bootstrap from the cube's existing draft history;
- cost almost nothing in server CPU or storage, need no GPU, and need no change to the global model;
- be transparent and reversible (show how well it's doing; reset at any time).

Out of scope for v1: bot deckbuilding (`build()`), cube recommendations (`recommend()`), and bots inside Draftmancer (those picks are made by Draftmancer, not CubeCobra).

## 3. How bots pick today (relevant code)

| Piece | Location |
|---|---|
| Model loading and `draft(pack, pool)` | `src/util/ml.ts`: encoder → `draft_decoder` → masked softmax over the pack |
| Bot pick requests during a draft | `src/client/pages/CubeDraftPage.tsx` → `POST /api/draftbots/batchpredict` (`src/router/routes/api/draftbots/batchpredict.ts`). The body is `{pack, picks}` oracle IDs, **with no cube ID**. |
| Per-pick rating display | `src/client/components/DecksPickBreakdown.tsx` → `POST /api/draftbots/predict` |
| Draft completion | `src/router/routes/draft/finish.ts`: writes `seat.pickorder` and calls `Draft.put` |
| Multiplayer (Draftmancer) drafts | `src/router/routes/api/draftmancer/publish.ts` (stores `DraftmancerLog` with each player's booster and pick) |
| Replaying a draft to recover pack contents at each pick | `getDrafterState(draft, seat, pickNumber)` in `src/util/draftutil.ts`, already used by `export_decks.ts` and the pick breakdown |
| Per-draft blob storage pattern | `seats/{id}.json` in `DATA_BUCKET` via `getObject`/`putObject` (`src/dynamo/models/draft.js`) |

## 4. Approach: learned cube traits plus per-card adjustments (Model "B+")

Keep the global model untouched. For each cube, learn two things from human picks:
- about 15 shared **trait weights** `θ` (rarity, color fit, card type, mana value, set mechanics, and how rarity and color fit matter more or less as the pack goes on);
- one faded **per-card adjustment** `b[c]` (by oracle ID), for cards that are outliers beyond their traits.

At pick time, both are added to the model's raw score:

```
score(c | pack, pool, cube) = z(c | pool) + θ_cube · φ(c, pool, pick) + w(pick) · b_cube[c]
w(pick)                     = (packSize − pickNum) / (packSize − 1)    # 1 at pick 1, 0 at the last pick
τ(pick)                     = 1 − w(pick)                               # pick progress, 0 → 1
p(c)                        = softmax over cards in pack of score
```

`z` is the draft decoder's existing output (the value before the softmax). `φ(c, pool, pick)` contains:

| Feature | Meaning |
|---|---|
| `r_U`, `r_R` | uncommon / rare indicator (the cube's own rarity setting; common is the reference) |
| `r_U·τ`, `r_R·τ` | the same, scaled by pick progress, so rarity can matter early but not late |
| `f`, `f·τ` | color fit: share of the pool's colored nonland cards sharing a color with `c` |
| creature, instant/sorcery, land | card type |
| MV ≤2, 3–4, ≥5 | mana-value bucket (nonland cards) |
| flashback, madness, threshold | set-mechanic tags from the card text (optional, set-dependent) |

**Why each part:**
- The **fade** `w` on `b`: per-card adjustments describe card quality, which drives early picks. A non-fading version made late picks worse (section 7).
- The **trait weights** generalize across cards. A newly added rare starts with the cube's learned "rare" weight instead of zero, and color fit lets the cube learn how strictly drafters stay in their colors, which was the largest single effect in testing.

Model "A" from earlier testing is the special case `θ = 0` (per-card adjustment only).

### 4.1 Learning rule

Each human pick is a training example: *(pack contents, pool so far, card the human took)*. The loss is the standard cross-entropy of the human's pick among the pack cards, `ℓ = −log p(humanPick)`. One gradient step per pick:

```
for each card j in pack:  g_j = p(j) − [j == humanPick]

θ    ← θ − η_θ · ( Σ_j g_j · φ(j, pool, pick) + λ_θ · θ )
b[j] ← clamp( b[j] − η_b · ( w(pick) · g_j + λ_b · b[j] ),  −B, B )      for each j in pack
```

Prototype settings (tuned on the oldest 70% of drafts only): `η_θ = 0.03`, `λ_θ = 0`, `η_b = 0.8`, `λ_b = 0.003`, `B = 3`.

- `η`: learning rates; `λ`: L2 shrinkage toward 0; `B`: cap on any single per-card adjustment.
- Cost per pick: one forward pass of the existing model (already done today), plus O(pack size × ~15) arithmetic. Storage is ~15 trait weights plus one number per card.

### 4.2 Which picks count

- **Human seats only.** Seats with `bot: true` are never used, or the bots would learn from themselves.
- **Only drafts of this cube** (`draft.cube === cubeId`), of type `d` (standard draft). Grid and sealed drafts are skipped in v1.
- Sources:
  - CubeCobra-native drafts (one human plus bots): replay with `getDrafterState`.
  - Draftmancer-published drafts: every human player's `booster`/`pick` from `DraftmancerLog` gives the examples directly. These are especially valuable because they contain several humans.
- Owner-controlled filter: *all drafters* (default) or *only me / an allowlist*. This keeps a public cube from being skewed by drive-by drafts, and lets an owner train toward their own judgment.

### 4.3 Warm-up

Optionally multiply by `n / (n + k)` (`n` = human picks learned from) so a cube with very little data behaves like today. In the prototype the best setting was `k = 0` (no ramp), because the cap and the fade already keep early adjustments small. Keep it as a safety knob, defaulting to a small `k`, and validate on more cubes.

### 4.4 Variants tried, and possible v2 extensions

- Tried in the prototype (section 7):
  - separate per-card adjustments for picks 1–5, 6–10 and 11–15 (splits the data too thin);
  - per-card only (A), traits only (B), and cube-specific synergy vectors (C).
- Tested and rejected for now: C's synergy term on top of B+ ("B+C", section 7.2). It needs 8 more numbers per card and was no more accurate than B+.

## 5. Data and storage

One JSON object per cube in `DATA_BUCKET`, following the existing `seats/{id}.json` pattern:

`botAdjustments/{cubeId}.json`
```json
{
  "version": 1,
  "modelHash": "<hash of model/draft_decoder/model.json>",
  "updatedAt": 1733616000000,
  "numPicks": 4520,
  "numDrafts": 104,
  "processedDraftIds": ["..."],
  "traitWeights": { "r_R": 0.86, "r_R*tau": -0.67, "colorfit": 2.06, "colorfit*tau": 1.59, "...": 0 },
  "adjustments": { "<oracleId>": 0.83, "<oracleId>": -1.2 },
  "stats": { "baseTop1": 0.41, "adjustedTop1": 0.58, "window": 500 }
}
```

- Size: about 540 numbers for a 540-card cube, a few KB.
- `processedDraftIds` makes updates idempotent: a draft is never counted twice.
- `modelHash`: when the global model is retrained, old adjustments were fitted against old scores. On mismatch, re-run the backfill automatically (or at least flag it).
- New cube settings fields (`src/dynamo/models/cube.js` and `src/datatypes/Cube.ts`): `botLearning: { enabled: boolean, source: 'all' | 'owner' | 'allowlist', allowlist?: string[] }`. Off by default.

Alternative: a small DynamoDB table keyed by cube ID. S3 matches existing patterns and needs no new infrastructure. Ask the maintainer which is preferred.

## 6. Implementation steps

### Step 1: `draft()` accepts adjustments (no behavior change)
- `src/util/ml.ts`: split `draft()` into `draftLogits(pack, pool)` (raw scores for pack cards) and `draft(pack, pool, adjust?)`, where `adjust(oracle) → number` is added to each pack card's raw score before the softmax. With no `adjust` the output is identical to today. Keeping it a callback keeps `ml.ts` independent of how the adjustment is computed.
- Unit tests: identical output with no or empty adjustments; a large positive adjustment flips the top pick.

### Step 2: Learning core
- New `src/util/botLearning.ts`:
  - `extractHumanPicks(draft, filter)` → `{pack, pool, pick}[]` (native replay via `getDrafterState`; Draftmancer via `DraftmancerLog`).
  - `cardTraits(card, pool, pick)` → `φ`, from data CubeCobra already has (cube rarity override or printing rarity, colors, mana value, type line, keywords).
  - `updateAdjustments(state, examples, hyperparams)` → new state. Pure function containing the rule in section 4.1, plus running prequential stats: before learning from each pick, record whether the base model and the adjusted model would have matched it.
  - `getAdjustments(cubeId)` / `saveAdjustments(cubeId, state)` (S3), with a short-TTL in-memory cache (about 60 s) for the inference path.
- Unit tests on the pure update and the pick extraction, using fixture drafts.

### Step 3: Live updates
- `finish.ts` and `draftmancer/publish.ts`: after `Draft.put`, if the cube has `botLearning.enabled`, call `learnFromDraft(cubeId, draft)` without awaiting it and log any error. The response to the user is never delayed or failed by learning.
- Concurrency: read-modify-write on one small object. `processedDraftIds` prevents double counting. A rare lost update between two drafts finishing in the same second is acceptable for v1; use S3 conditional writes (ETag) if the maintainer prefers.

### Step 4: Bots use the adjustments
- `batchpredict.ts` and `predict.ts`: accept an optional `cubeId` (Joi-validated). When present and learning is enabled, load the cached adjustments and pass them to `draft()`.
- `CubeDraftPage.tsx`: send `cube.id` with batchpredict requests.
- `DecksPickBreakdown.tsx`: send the cube ID too, so the pick breakdown shows the learned bot's view (optionally with a base/learned toggle).

### Step 5: Backfill
- New owner-only endpoint `POST /cube/api/botlearning/:id/backfill`: walks `Draft.getByCube` (paged), extracts human picks in chronological order, runs a few epochs (about 3–5) of the update, and saves the result. It runs as a background task with a rate limit (e.g. once per hour per cube). About 100 drafts means roughly 5k forward passes, a few seconds of CPU.
- Also runs automatically the first time the setting is enabled, and when `modelHash` changes.

### Step 6: Owner UI
- Cube settings: an enable toggle, a source selector, and a "Reset learning" button.
- A small stats line: "Learned from 104 drafts / 4,520 picks. Bots now match human picks 58% of the time (base model: 41%)."
- Optional: a "most changed cards" list (largest positive and negative adjustments), which is fun for cube owners and doubles as a debugging aid.

## 7. Validation (do this first, before any site changes)

### 7.1 Phase 0 results: [Remastered] Odyssey Block (555 cards)

Data: all of the cube's drafts downloaded from cubecobra.com (121 standard drafts). 108 could be replayed exactly: every human pick matched the reconstructed pack. 13 older or redrafted records had inconsistent seat data and were excluded. That leaves 4,860 human picks with an average of 8 cards per pack, where random guessing would match 22% of picks. Base scores come from the production model in `cubecobra-public/model/`.

"Agreement" is how often the bot's top choice equals the card the human took. All numbers below are on the **newest 30% of drafts (1,485 picks), which were never used for tuning.**

| Variant | Agreement (live) | Log-loss (live) | Agreement (frozen) |
|---|---|---|---|
| Base model (today) | 50.2% | 1.416 | 50.2% |
| Per-card adjustment, no fade | 51.4% | 1.278 | 49.8% |
| Separate adjustments per pick phase | 53.1% | 1.258 | 52.2% |
| **Per-card adjustment with fade (chosen)** | **55.5%** | **1.242** | **54.6%** |

"Live" means each draft was predicted using only drafts before it, then learned from, which is exactly how the feature would behave on the site. "Frozen" means it learned once from the oldest 70% and then stopped, like a backfill with no further updates.

Breakdown for the chosen variant (live, newest 30%):

| Picks | Base | Learned |
|---|---|---|
| 1–3 | 36.4% | 49.2% |
| 4–8 | 39.8% | 46.7% |
| 9–15 | 63.5% | 64.5% |

The non-fading version made picks 9–15 worse (63.5% → 59.2%), which is why the fade is part of the design.

What it learned (largest adjustments over all drafts):
- **Taken more than the model expects:** Wild Mongrel, Cephalid Constable, Cephalid Broker, Commander Eesha, Battle Screech, Kirtar's Wrath, Cephalid Looter, Glory, Pianna, Werebear, Wonder, Squirrel Nest, Mutilate.
- **Taken less than the model expects:** Krosan Archer, Aven Flock, Auramancer, Reckless Charge, Steamclaw, Crackling Club, Cabal Surgeon, Refresh, Longhorn Firebeast, Sungrass Egg.
- **Most repeated base-model misses:** it wanted Auramancer and the drafter took Patrol Hound (6×); it wanted Lonely Sandbar and the drafter took Cephalid Looter (5×).

**Caveats.**
- This is one cube, and almost all picks come from one drafter, so it measures agreement with that drafter.
- The fade variant was chosen after comparing four variants on the test drafts. Hyperparameters were tuned on the oldest 70% only, but there is some selection effect.
- Next: repeat on several other cubes (typical and unusual) using the public pick export, to check that it never makes things worse.

### 7.2 Model comparison: A, B, B+ and C

Same data, split and protocol as above (newest 33 drafts, 1,485 picks, never used for tuning). The models:
- **A:** per-card adjustment only.
- **B:** trait weights only.
- **B+:** trait weights plus per-card adjustments (section 4).
- **C:** per-card adjustment plus cube-specific synergy vectors, where each card has 8 learned numbers and scores higher when they line up with the pool's average. C is averaged over 3 random seeds.

| | Base | A | B | **B+** | C |
|---|---|---|---|---|---|
| **Agreement, live** | 50.2% | 55.5% | 52.5% | **58.9%** | 56.1% |
| Picks 1–3 | 36.4% | **49.2%** | 38.7% | 48.8% | 48.1% |
| Picks 4–8 | 39.8% | 46.7% | 38.0% | **48.7%** | 46.0% |
| Picks 9–15 | 63.5% | 64.5% | 68.8% | **70.6%** | 66.8% |
| Log-loss, live | 1.416 | 1.242 | 1.280 | **1.102** | 1.171 |
| **Agreement, frozen** | 50.2% | 54.6% | 52.0% | **59.3%** | 55.2% |
| Learned numbers | 0 | ~300 | 15 | ~315 | ~2,700 |

How often a rare is taken, in packs with at least one rare:

| Picks | Human | Base | A | B | B+ | C |
|---|---|---|---|---|---|---|
| 1–3 | 23.2% | 10.3% | 22.1% | 34.2% | 23.5% | 22.8% |
| 4–8 | 21.1% | 9.4% | 24.8% | 22.0% | 21.7% | 21.9% |
| 9–15 | 27.0% | 35.2% | 49.7% | 32.7% | 37.1% | 37.9% |

What B+ learned:
- **Color fit:** `+2.06`, plus `+1.59 × τ`. This is the largest effect: drafters of this cube stay in their colors much more strictly than the global model expects, and more so as the pack goes on.
- **Rare:** `+0.86`, minus `0.67 × τ`. Rares get a boost early that has mostly faded by the end of the pack.
- **Uncommon:** `+0.22`, minus `0.48 × τ`.
- **Card type:** instant/sorcery `+0.48`, creature `+0.35`, land `−0.26`.
- **Mechanics:** madness `+0.33`, threshold `+0.13`, flashback about 0. Mana value buckets were about 0.

What C's synergy vectors found: real archetypes mixed with a strong color signal. Wild Mongrel's nearest cards are Basking Rootwalla and Werebear (madness and threshold), Cephalid Looter's are Cephalid Broker and Wonder, and Squirrel Nest's are Nut Collector and the Mystics. C's gain over A was within seed noise, it was sensitive to its learning rate, and most of its gain disappeared when frozen.

**B+C (B+ plus C's synergy term)**, tuned the same way and averaged over 3 seeds, against B+:

| | B+ | B+C |
|---|---|---|
| Agreement, live | 58.9% | 58.6% (58.4–58.9) |
| Picks 1–3 / 4–8 / 9–15 | 48.8 / 48.7 / 70.6% | 49.0 / 47.8 / 70.5% |
| Log-loss, live | 1.102 | 1.097 |
| Agreement, frozen | 59.3% | 58.6% |
| Rare rate, picks 9–15 (human 27.0%) | 37.1% | 34.8% |

Conclusion: no meaningful gain. The trait weights already capture most of what the synergy vectors were picking up, especially color fit. The learned trait weights barely changed when the synergy term was added. With the traits present, the vectors became much less clearly organized by archetype. B+ stays the proposal.

Prototype scripts:
- `extract.py`: deck pages → drafts and card map.
- `replay.js`: port of `getDrafterState`, plus base model scores and pools.
- `features.py`: card traits.
- `learn.py` / `variants.py`: Model A and its variants.
- `modelB/`: B and B+.
- `modelC/`: C.

### 7.3 Method

**Phase 0: offline prototype**, a standalone Node script using public data:
- Model: `s3://cubecobra-public/model/` (public; same files production loads).
- Picks: `s3://cubecobra-public/export/picks/` and `cubeInstances/`. Exported picks carry `cube`, `owner` and the pack/pool at each pick. Filter to the target cube.
- Split chronologically (train on the first 70% of drafts, test on the last 30%), and also run prequentially (predict each pick, then learn from it).
- Metrics: top-1 agreement with the human pick, and mean log-likelihood of the human pick. Report base vs adjusted.
- Sweep `η`, `λ`, `B`, `k`, and check with a handful of other cubes (typical and unusual) that the method never makes things worse once warm-up has passed.
- Caveat: exports are quarterly, so the most recent drafts may be missing. That's fine for proving the method.

These numbers go in the upstream issue and PR description; they're the strongest argument for the change.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Noisy or small data makes the bots worse | L2 shrinkage, an adjustment cap, the warm-up blend, and stats shown to the owner. |
| Bad-faith or low-skill drafts on public cubes | Off by default; owner-only or allowlist source option; reset button. |
| Bots learn the playgroup's habits, not "correct" picks | This is the intended behavior. Restrict to the owner if they want their own judgment. |
| Global model retrain invalidates adjustments | `modelHash` check triggers a re-backfill. |
| Server load | Per draft: one forward pass per human pick, which is already the cost of the pick-breakdown page. Backfill is rate-limited and paged. |
| Inference latency | Adjustments cached in memory; adding them costs O(pack size). |
| Many server instances see stale adjustments | A 60 s cache TTL is fine; bots being one draft behind doesn't matter. |

## 9. PR breakdown (CONTRIBUTING asks for small PRs)

1. **Issue / design discussion** with Phase 0 results. Agree on storage, defaults, and UI placement before writing site code.
2. **PR A:** `draft()` accepts optional adjustments, plus tests. No behavior change; trivially safe to merge.
3. **PR B:** learning core, storage, live hooks, backfill, and cube setting (feature flagged off).
4. **PR C:** owner UI, `cubeId` wiring in batchpredict/predict, and stats display.

## 10. Open questions for the maintainer

- S3 object vs a new DynamoDB table for adjustments?
- Is fire-and-forget learning in the web process acceptable, or should it go through an existing jobs/queue mechanism?
- Should the feature be generally available or start limited (e.g. beta flag or patrons)?
- Should Draftmancer-published drafts count by default?
- Is a "base vs learned" toggle in the pick breakdown wanted, or is it too much UI?
