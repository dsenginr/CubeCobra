// Replays each draft (port of getDrafterState in CubeCobra src/util/draftutil.ts), and for every
// human pick records the pack, the pool so far, the human's pick, and the base model's raw scores
// (draft_decoder output before softmax) for each pack card.
// Usage: node replay.js <data_dir> <model_dir>
const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs-node');

const [dataDir, modelDir] = process.argv.slice(2);
const drafts = JSON.parse(fs.readFileSync(path.join(dataDir, 'drafts.json')));
const { id2oracle } = JSON.parse(fs.readFileSync(path.join(dataDir, 'cardmap.json')));
const indexToOracle = JSON.parse(fs.readFileSync(path.join(modelDir, 'indexToOracleMap.json')));
const oracleToIndex = Object.fromEntries(Object.entries(indexToOracle).map(([k, v]) => [v, parseInt(k, 10)]));
const numOracles = Object.keys(oracleToIndex).length;

// ---- port of flattenSteps / defaultStepsForLength / getStepList ----
const flattenSteps = (steps, pack) => {
  const res = [];
  let pick = 0;
  for (const step of steps) {
    const amount = step.amount || 1;
    for (let i = 0; i < (step.amount ? step.amount : 1); i++) {
      if (step.action !== 'pass') {
        pick += 1;
        res.push({ pick, action: step.action, pack });
      } else {
        res.push({ pick, action: step.action, pack });
      }
    }
    void amount;
  }
  return res;
};
const defaultStepsForLength = (length) => {
  const steps = [];
  for (let i = 0; i < length; i++) steps.push({ action: 'pick', amount: 1 }, { action: 'pass', amount: 1 });
  steps.pop(); // normalizeDraftSteps drops the trailing pass
  return steps;
};
const getStepList = (initialState) =>
  initialState[0].flatMap((pack, packIndex) => [
    ...flattenSteps(pack.steps || defaultStepsForLength(pack.cards.length), packIndex),
    { pack: packIndex + 1, action: 'endpack' },
  ]);

// Returns [{seat, pack, pick, cardsInPack:[cardIdx], pool:[cardIdx], selection}] for every pick of every seat.
const replay = (draft) => {
  const steps = getStepList(draft.InitialState);
  const n = draft.seats.length;
  const states = draft.seats.map((s) => ({
    picked: [],
    pickQueue: s.pickorder.slice(),
    trashQueue: s.trashorder.slice(),
    cardsPicked: s.cardsPicked,
  }));
  const events = [];
  let packs = [];
  let offset = 0;
  for (const step of steps) {
    if (step.pick === 1 && step.action !== 'pass') {
      packs = draft.InitialState.map((seatPacks) => seatPacks[step.pack].cards.slice());
      offset = 0;
    }
    for (let i = 0; i < n; i++) {
      const seat = states[i];
      const slot = (i + offset) % n;
      if (step.action === 'pick' || step.action === 'pickrandom') {
        const cardsInPack = packs[slot].slice();
        let picked = seat.pickQueue.pop();
        if (picked === -1) picked = cardsInPack.find((c) => seat.cardsPicked.includes(c));
        events.push({ seat: i, pack: step.pack, pick: step.pick, action: step.action, cardsInPack, pool: seat.picked.slice(), selection: picked });
        seat.picked.push(picked === undefined ? -1 : picked);
        packs[slot] = packs[slot].filter((c) => c !== picked);
      } else if (step.action === 'trash' || step.action === 'trashrandom') {
        const trashed = seat.trashQueue.pop();
        packs[slot] = packs[slot].filter((c) => c !== trashed);
      }
    }
    if (step.action === 'pass') {
      const passLeft = step.pack % 2 === 0;
      offset = (offset + (passLeft ? 1 : n - 1)) % n;
    }
  }
  return events;
};

const multiHot = (indices) => {
  const v = new Float32Array(numOracles);
  for (const i of indices) if (i !== undefined) v[i] = 1;
  return v;
};

(async () => {
  const encoder = await tf.loadGraphModel(`file://${path.resolve(modelDir, 'encoder/model.json')}`);
  const decoder = await tf.loadGraphModel(`file://${path.resolve(modelDir, 'draft_decoder/model.json')}`);
  const out = [];
  let skipped = { notInPack: 0, unknownPick: 0, random: 0 };
  for (const [di, draft] of drafts.entries()) {
    const oracleOf = (ci) => id2oracle[draft.cards[ci]];
    const events = replay(draft).filter((e) => !draft.seats[e.seat].bot);
    // batch all of this draft's human picks through the model
    const valid = [];
    for (const e of events) {
      if (e.action === 'pickrandom') { skipped.random++; continue; }
      if (!e.cardsInPack.includes(e.selection)) { skipped.notInPack++; continue; }
      const pick = oracleOf(e.selection);
      if (oracleToIndex[pick] === undefined) { skipped.unknownPick++; continue; }
      valid.push(e);
    }
    if (!valid.length) continue;
    const batch = valid.map((e) => multiHot(e.pool.map((c) => oracleToIndex[oracleOf(c)])));
    const flat = new Float32Array(batch.length * numOracles);
    batch.forEach((v, i) => flat.set(v, i * numOracles));
    const logits = tf.tidy(() => decoder.predict(encoder.predict(tf.tensor2d(flat, [batch.length, numOracles]))).arraySync());
    valid.forEach((e, bi) => {
      const pack = [...new Set(e.cardsInPack.map(oracleOf))].filter((o) => oracleToIndex[o] !== undefined);
      out.push({
        draft: di,
        draftId: draft.id,
        date: draft.date,
        owner: draft.seats[e.seat].owner,
        packNum: e.pack,
        pickNum: e.pick,
        pack,
        z: pack.map((o) => logits[bi][oracleToIndex[o]]),
        pick: oracleOf(e.selection),
        poolSize: e.pool.length,
        pool: e.pool.map(oracleOf).filter((o) => o && oracleToIndex[o] !== undefined),
      });
    });
    process.stdout.write(`\rdraft ${di + 1}/${drafts.length}, examples ${out.length}`);
  }
  console.log('\nskipped', skipped);
  fs.writeFileSync(path.join(dataDir, 'examples.json'), JSON.stringify(out));
})();
