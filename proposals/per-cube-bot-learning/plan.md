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

## 4. Approach: a learned per-card adjustment for each cube

Keep the global model untouched. For each cube, learn one number `b[c]` per card (by oracle ID). At pick time, add it to the model's raw score:

```
score(c | pack, pool, cube) = z(c | pool) + w(pick) · b_cube[c]
w(pick)                     = (packSize − pickNum) / (packSize − 1)    # 1 at pick 1, 0 at the last pick
p(c)                        = softmax over cards in pack of score
```

`z` is the draft decoder's existing output (the value before the softmax). `w` fades the adjustment out over each pack. Early picks are mostly about card quality, which is what the adjustment learns. Late picks are mostly about staying in your colors, which the base model already handles well, and the prototype showed a non-fading adjustment made late picks worse (section 7).

### 4.1 Learning rule

Each human pick is a training example: *(pack contents, pool so far, card the human took)*. The loss is the standard cross-entropy of the human's pick among the pack cards. The gradient with respect to the per-card adjustments is simple:

```
for each card j in pack:
    g_j = w(pick) · (p(j) − [j == humanPick])
    b[j] ← b[j] − η · (g_j + λ · b[j])
b[j] ← clamp(b[j], −B, B)
```

Prototype settings: `η = 0.4`, `λ = 0`, `B = 3` (tuned on the oldest 70% of drafts only).

- `η`: learning rate; `λ`: L2 shrinkage toward 0, so sparse evidence doesn't swing picks wildly; `B`: cap on any single adjustment.
- Effect: if humans keep taking card X over cards the bot preferred, X's adjustment rises and theirs fall. Because `z` still depends on the pool, color and synergy awareness from the global model is preserved. The adjustment captures how *this cube* values each card.
- Cost per pick: one forward pass of the existing model (already done today) plus O(pack size) arithmetic.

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

- Tried in the prototype: separate adjustments for picks 1–5, 6–10 and 11–15. This was better than no fade but worse than the single faded adjustment, because it splits already-thin data three ways.
- Possible later: a small pool-aware term (adjustment × overlap with the pool's colors) if the faded adjustment plateaus.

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
- `src/util/ml.ts`: split `draft()` into `draftLogits(pack, pool)` (raw scores for pack cards) and `draft(pack, pool, adjustments?, alpha?)`, which applies `z + α·b` before the softmax. With no adjustments the output is identical to today.
- Unit tests: identical output with no or empty adjustments; a large positive adjustment flips the top pick.

### Step 2: Learning core
- New `src/util/botLearning.ts`:
  - `extractHumanPicks(draft, filter)` → `{pack, pool, pick}[]` (native replay via `getDrafterState`; Draftmancer via `DraftmancerLog`).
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

Prototype scripts: `extract.py` (pages → drafts and card map), `replay.js` (port of `getDrafterState`, plus base model scores), `learn.py` / `variants.py` (learning and evaluation).

### 7.2 Method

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
