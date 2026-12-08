"""Offline evaluation of per-cube learned adjustments on top of the base draft model.

score(c) = z(c | pool) + alpha * b[c];  p = softmax over pack
update per human pick:  b[j] -= lr * (p[j] - 1[j == pick] + l2 * b[j]);  clamp to [-cap, cap]
alpha = n / (n + k), n = number of picks learned from so far

Usage: python3 -I learn.py <data_dir>
"""
import json, math, sys, itertools, collections

data_dir = sys.argv[1]
ex = json.load(open(f'{data_dir}/examples.json'))
names = json.load(open(f'{data_dir}/cardmap.json'))['oracle2name']
ex.sort(key=lambda e: (e['date'], e['packNum'], e['pickNum']))
# drop duplicate draft records (identical human pick sequences), keeping the earliest
_seq = collections.defaultdict(list)
for e in ex:
    _seq[e['draft']].append((tuple(sorted(e['pack'])), e['pick']))
_seen, _keep = set(), set()
for d in sorted(_seq, key=lambda d: next(x['date'] for x in ex if x['draft'] == d)):
    key = tuple(_seq[d])
    if key not in _seen:
        _seen.add(key)
        _keep.add(d)
print(f'duplicate draft records removed: {len(_seq) - len(_keep)}')
ex = [e for e in ex if e['draft'] in _keep]
drafts = sorted({e['draft'] for e in ex}, key=lambda d: next(x['date'] for x in ex if x['draft'] == d))
by_draft = collections.defaultdict(list)
for e in ex:
    by_draft[e['draft']].append(e)


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [x / s for x in es]


class Learner:
    def __init__(self, lr, l2, cap, k):
        self.lr, self.l2, self.cap, self.k = lr, l2, cap, k
        self.b = collections.defaultdict(float)
        self.n = 0

    def alpha(self):
        return 1.0 if self.k == 0 else self.n / (self.n + self.k)

    def probs(self, e, use=True):
        a = self.alpha() if use else 0.0
        return softmax([z + a * self.b[c] for z, c in zip(e['z'], e['pack'])])

    def update(self, e):
        p = softmax([z + self.b[c] for z, c in zip(e['z'], e['pack'])])  # learn on the full-strength score
        for c, pj in zip(e['pack'], p):
            g = pj - (1.0 if c == e['pick'] else 0.0) + self.l2 * self.b[c]
            self.b[c] = max(-self.cap, min(self.cap, self.b[c] - self.lr * g))
        self.n += 1


def score(e, p):
    i = e['pack'].index(e['pick'])
    top = max(range(len(p)), key=p.__getitem__)
    return (1 if top == i else 0), -math.log(max(p[i], 1e-12))


def evaluate(examples, learner, use=True):
    hits = nll = 0
    for e in examples:
        h, l = score(e, learner.probs(e, use))
        hits += h
        nll += l
    return hits / len(examples), nll / len(examples)


def prequential(draft_ids, hp):
    """Predict each draft with what was learned from earlier drafts only, then learn from it (= live behaviour)."""
    L = Learner(**hp)
    rows = []
    for d in draft_ids:
        for e in by_draft[d]:
            h0, l0 = score(e, L.probs(e, use=False))
            h1, l1 = score(e, L.probs(e))
            rows.append((h0, l0, h1, l1, e))
        for e in by_draft[d]:
            L.update(e)
    return rows, L


def summarize(rows):
    n = len(rows)
    return dict(n=n, base_top1=sum(r[0] for r in rows) / n, base_nll=sum(r[1] for r in rows) / n,
                adj_top1=sum(r[2] for r in rows) / n, adj_nll=sum(r[3] for r in rows) / n)


def fmt(s):
    return (f"n={s['n']:5d}  top-1 {100*s['base_top1']:.1f}% -> {100*s['adj_top1']:.1f}%   "
            f"log-loss {s['base_nll']:.3f} -> {s['adj_nll']:.3f}")


cut = int(len(drafts) * 0.7)
train_d, test_d = drafts[:cut], drafts[cut:]
print(f"{len(ex)} human picks from {len(drafts)} drafts; avg pack size {sum(len(e['pack']) for e in ex)/len(ex):.1f}")
print(f"random-guess top-1: {100*sum(1/len(e['pack']) for e in ex)/len(ex):.1f}%")

# ---- hyperparameter search: prequential on the first 70% only ----
grid = dict(lr=[0.05, 0.1, 0.2, 0.4], l2=[0.0, 0.01, 0.05], cap=[2.0, 4.0, 8.0], k=[0, 100, 300])
best = None
for vals in itertools.product(*grid.values()):
    hp = dict(zip(grid.keys(), vals))
    rows, _ = prequential(train_d, hp)
    s = summarize(rows)
    if best is None or s['adj_nll'] < best[0]['adj_nll']:
        best = (s, hp)
hp = best[1]
print('chosen hyperparameters (tuned on first 70% of drafts only):', hp)

# ---- 1. live simulation over the whole history ----
rows, L_all = prequential(drafts, hp)
print('\nLive simulation (each draft predicted using only earlier drafts):')
print('  all drafts        ', fmt(summarize(rows)))
half = len(rows) // 2
print('  second half       ', fmt(summarize(rows[half:])))

# ---- 2. held-out test: learn from first 70%, never see last 30% ----
L = Learner(**hp)
train_ex = [e for d in train_d for e in by_draft[d]]
for _ in range(3):
    for e in train_ex:
        L.update(e)
test_ex = [e for d in test_d for e in by_draft[d]]
b0, b1 = evaluate(test_ex, L, use=False), evaluate(test_ex, L)
print(f'\nHeld-out test (train on {len(train_d)} oldest drafts, test on {len(test_d)} newest):')
print(f"  n={len(test_ex):5d}  top-1 {100*b0[0]:.1f}% -> {100*b1[0]:.1f}%   log-loss {b0[1]:.3f} -> {b1[1]:.3f}")

# ---- breakdown by pick phase (live simulation, second half) ----
print('\nBy pick position (live simulation, second half):')
for lo, hi in [(1, 3), (4, 8), (9, 15)]:
    sub = [r for r in rows[half:] if lo <= r[4]['pickNum'] <= hi]
    if sub:
        print(f'  picks {lo:2d}-{hi:2d}     ', fmt(summarize(sub)))

# ---- what the bots learned (from all drafts) ----
adj = sorted(L_all.b.items(), key=lambda kv: kv[1])
print('\nCards drafters value MORE than the base model (largest positive adjustments):')
for o, v in adj[::-1][:15]:
    print(f'  {v:+.2f}  {names.get(o, o)}')
print('\nCards drafters value LESS than the base model (largest negative adjustments):')
for o, v in adj[:15]:
    print(f'  {v:+.2f}  {names.get(o, o)}')

# ---- base model's confident misses: card humans took vs card the model wanted ----
miss = collections.Counter()
for e in ex:
    p = softmax(e['z'])
    top = max(range(len(p)), key=p.__getitem__)
    if e['pack'][top] != e['pick']:
        miss[(e['pack'][top], e['pick'])] += 1
print('\nMost repeated disagreements (base model wanted X, drafter took Y):')
for (a, b), c in miss.most_common(12):
    print(f'  {c}x  wanted {names.get(a, a)}  /  took {names.get(b, b)}')

json.dump({'hyperparameters': hp, 'adjustments': {names.get(o, o): round(v, 3) for o, v in adj[::-1]}},
          open(f'{data_dir}/learned_adjustments.json', 'w'), indent=1)
