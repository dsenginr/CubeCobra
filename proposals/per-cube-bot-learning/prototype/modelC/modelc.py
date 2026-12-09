"""Model C (cube-specific synergy vectors) vs Base and Model A, same protocol as variants.py.

Model A:  s_c = z_c + w(t) b_c
Model C:  s_c = z_c + w(t) b_c + v_c . m(P),   m(P) = sum_{p in P} v_p / (|P| + kappa)
C-only:   s_c = z_c + v_c . m(P)               (b fixed at 0)
w(t) = (15 - t) / 14.  Online SGD per human pick, after predicting the whole draft.

Usage: python3 -I modelc.py <data_dir> [quick]
"""
import json, math, sys, itertools, collections, time
import numpy as np

data_dir = sys.argv[1]
QUICK = len(sys.argv) > 2
ex = json.load(open(f'{data_dir}/examples.json'))
feat = json.load(open(f'{data_dir}/card_features.json'))
ex.sort(key=lambda e: (e['date'], e['packNum'], e['pickNum']))
order = []
for e in ex:
    if e['draft'] not in order:
        order.append(e['draft'])
by = collections.defaultdict(list)
for e in ex:
    by[e['draft']].append(e)
cut = int(len(order) * 0.7)
train_d, test_d = order[:cut], order[cut:]

oracles = sorted({o for e in ex for o in e['pack'] + e['pool'] + [e['pick']]})
idx = {o: i for i, o in enumerate(oracles)}
N = len(oracles)
name = [feat.get(o, {}).get('name', o) for o in oracles]
is_rare = np.array([feat.get(o, {}).get('rarity') in ('rare', 'mythic') for o in oracles])
colors = [''.join(sorted(feat.get(o, {}).get('colors') or [])) for o in oracles]

# compact examples
P = {}
for d in order:
    rows = []
    for e in by[d]:
        pack = np.array([idx[o] for o in e['pack']])
        rows.append(dict(pack=pack, z=np.array(e['z'], dtype=float), y=e['pack'].index(e['pick']),
                         pool=np.array([idx[o] for o in e['pool']], dtype=int), t=e['pickNum']))
    P[d] = rows

# "rarely seen": number of earlier drafts in which the human's pick appeared in a pack
seen_drafts = collections.defaultdict(int)
rare_seen = {}
for d in order:
    for k, r in enumerate(P[d]):
        rare_seen[(d, k)] = seen_drafts[r['pack'][r['y']]] <= 3
    for c in {c for r in P[d] for c in r['pack']}:
        seen_drafts[c] += 1


def fade(t):
    return max(0.0, (15 - t) / 14)


class Model:
    """mode: 'base', 'A', 'C', 'Conly'"""

    def __init__(self, mode, lr_b=0.4, l2_b=0.0, cap=3.0, r=4, kappa=5.0, lr_v=0.1, l2_v=0.0, init=0.1, seed=0):
        self.mode = mode
        self.lr_b, self.l2_b, self.cap = lr_b, l2_b, cap
        self.kappa, self.lr_v, self.l2_v = kappa, lr_v, l2_v
        self.b = np.zeros(N)
        rng = np.random.default_rng(seed)
        self.v = rng.normal(0, init, size=(N, r)) if mode in ('C', 'Conly') else None

    def scores(self, r):
        s = r['z'].copy()
        if self.mode in ('A', 'C'):
            s += fade(r['t']) * self.b[r['pack']]
        if self.mode in ('C', 'Conly'):
            m = self.v[r['pool']].sum(0) / (len(r['pool']) + self.kappa)
            s += self.v[r['pack']] @ m
        return s

    def update(self, r):
        if self.mode == 'base':
            return
        pack, pool = r['pack'], r['pool']
        a = max(fade(r['t']), 1e-3)
        s = r['z'].copy()
        if self.mode in ('A', 'C'):
            s += a * self.b[pack]
        if self.mode in ('C', 'Conly'):
            denom = len(pool) + self.kappa
            m = self.v[pool].sum(0) / denom
            vp = self.v[pack]
            s += vp @ m
        p = np.exp(s - s.max()); p /= p.sum()
        g = p.copy(); g[r['y']] -= 1.0
        if self.mode in ('A', 'C'):
            gb = a * g + self.l2_b * self.b[pack]
            np.add.at(self.b, pack, -self.lr_b * gb)
            self.b[pack] = np.clip(self.b[pack], -self.cap, self.cap)
        if self.mode in ('C', 'Conly'):
            g_pack = np.outer(g, m) + self.l2_v * vp                  # d/dv_j, j in pack
            g_pool = (g @ vp) / denom                                  # d/dv_p, same for every p in pool
            if len(pool):
                gp = np.broadcast_to(g_pool, (len(pool), g_pool.shape[0])) + self.l2_v * self.v[pool]
                np.add.at(self.v, pool, -self.lr_v * gp)
            np.add.at(self.v, pack, -self.lr_v * g_pack)


def predict(model, r):
    s = model.scores(r)
    p = np.exp(s - s.max()); p /= p.sum()
    top = int(np.argmax(s))
    return top, -math.log(max(p[r['y']], 1e-12))


def live(drafts, model):
    out = []  # (draft, k, top, nll)
    for d in drafts:
        for k, r in enumerate(P[d]):
            top, nll = predict(model, r)
            out.append((d, k, top, nll))
        for r in P[d]:
            model.update(r)
    return out


def frozen(model):
    for d in train_d:
        for r in P[d]:
            model.update(r)
    return [(d, k, *predict(model, r)) for d in test_d for k, r in enumerate(P[d])]


def mean_nll(rows):
    return sum(x[3] for x in rows) / len(rows)


# ---------------- metrics ----------------
def agree(rows, lo=1, hi=15, filt=None):
    sel = [x for x in rows if lo <= P[x[0]][x[1]]['t'] <= hi and (filt is None or filt(x))]
    return sum(1 for x in sel if x[2] == P[x[0]][x[1]]['y']) / len(sel), len(sel)


def rare_rates(rows, lo=1, hi=15):
    sel = [x for x in rows if lo <= P[x[0]][x[1]]['t'] <= hi and is_rare[P[x[0]][x[1]]['pack']].any()]
    hum = sum(is_rare[P[x[0]][x[1]]['pack'][P[x[0]][x[1]]['y']]] for x in sel) / len(sel)
    bot = sum(is_rare[P[x[0]][x[1]]['pack'][x[2]]] for x in sel) / len(sel)
    return hum, bot, len(sel)


def test_rows(rows):
    tset = set(test_d)
    return [x for x in rows if x[0] in tset]


def summarize(rows_live, rows_frozen):
    T = test_rows(rows_live)
    res = dict(live=agree(T)[0], p13=agree(T, 1, 3)[0], p48=agree(T, 4, 8)[0], p915=agree(T, 9, 15)[0],
               nll=mean_nll(T), frozen=agree(rows_frozen)[0],
               rarely=agree(T, filt=lambda x: rare_seen[(x[0], x[1])])[0])
    for lo, hi, key in [(1, 3, 'r13'), (4, 8, 'r48'), (9, 15, 'r915'), (1, 15, 'rall')]:
        h, b, n = rare_rates(T, lo, hi)
        res[key] = b
        res['h_' + key] = h
    return res


SEEDS = [0, 1, 2]
t0 = time.time()
print(f'{len(ex)} picks, {len(order)} drafts, {N} cards; tuning drafts {len(train_d)}, test drafts {len(test_d)} '
      f'({sum(len(P[d]) for d in test_d)} picks); rarely-seen test picks: '
      f'{sum(1 for d in test_d for k in range(len(P[d])) if rare_seen[(d, k)])}')

# ---- Base and Model A sanity check ----
results = {}
for mode in ('base', 'A'):
    results[mode] = summarize(live(order, Model(mode)), frozen(Model(mode)))
print(f"sanity: base live {100*results['base']['live']:.1f}%  A live {100*results['A']['live']:.1f}%  "
      f"A frozen {100*results['A']['frozen']:.1f}%  (expect 50.2 / 55.5 / 54.6)")

# ---- tune C and C-only on tuning drafts only (live log-loss, mean over seeds) ----
if QUICK:
    grid = dict(r=[4], kappa=[5.0], lr_v=[0.1, 0.5], l2_v=[0.0], init=[0.1])
else:
    grid = dict(r=[2, 4, 8], kappa=[2.0, 5.0, 10.0], lr_v=[0.05, 0.1, 0.2, 0.5, 1.0], l2_v=[0.0, 0.01, 0.05],
                init=[0.03, 0.1, 0.3])
chosen = {}
for mode in ('Conly', 'C'):
    best = None
    for vals in itertools.product(*grid.values()):
        hp = dict(zip(grid.keys(), vals))
        nll = np.mean([mean_nll(live(train_d, Model(mode, seed=s, **hp))) for s in SEEDS])
        if best is None or nll < best[0]:
            best = (nll, hp)
    chosen[mode] = best[1]
    print(f'{mode}: chosen {best[1]} (tuning live log-loss {best[0]:.4f}; base on tuning drafts '
          f'{mean_nll(live(train_d, Model("base"))):.4f}, A {mean_nll(live(train_d, Model("A"))):.4f})  [{time.time()-t0:.0f}s]')

# ---- evaluate over seeds ----
per_seed = {}
for mode in ('Conly', 'C'):
    per_seed[mode] = [summarize(live(order, Model(mode, seed=s, **chosen[mode])),
                                frozen(Model(mode, seed=s, **chosen[mode]))) for s in SEEDS]

keys = [('live', 'Live agreement, all picks', True), ('p13', '  picks 1-3', True), ('p48', '  picks 4-8', True),
        ('p915', '  picks 9-15', True), ('nll', 'Live log-loss', False), ('frozen', 'Frozen agreement', True),
        ('r13', 'Rare rate picks 1-3', True), ('r48', 'Rare rate picks 4-8', True), ('r915', 'Rare rate picks 9-15', True),
        ('rall', 'Rare rate all', True), ('rarely', 'Rarely-seen agreement', True)]


def cell(v, pct):
    return f'{100*v:.1f}%' if pct else f'{v:.3f}'


def cellseeds(vs, pct):
    m, lo, hi = np.mean(vs), min(vs), max(vs)
    return (f'{100*m:.1f}% [{100*lo:.1f}-{100*hi:.1f}]' if pct else f'{m:.3f} [{lo:.3f}-{hi:.3f}]')


print('\n| Metric (test drafts) | Human | Base | A | C-only-synergy | C |')
print('|---|---|---|---|---|---|')
for k, label, pct in keys:
    hum = cell(results['base']['h_' + k], True) if k.startswith('r') and k != 'rarely' else ''
    row = [label, hum, cell(results['base'][k], pct), cell(results['A'][k], pct)]
    for mode in ('Conly', 'C'):
        row.append(cellseeds([s[k] for s in per_seed[mode]], pct))
    print('| ' + ' | '.join(row) + ' |')
print('(C columns: mean over seeds 0,1,2 [min-max])')

# ---- interpretability: neighbours by cosine of v after live training over all drafts ----
m = Model('C', seed=0, **chosen['C'])
live(order, m)
draft_count = collections.Counter()
for d in order:
    for c in {c for r in P[d] for c in r['pack']}:
        draft_count[c] += 1
elig = np.array([draft_count[i] >= 5 for i in range(N)])
V = m.v / (np.linalg.norm(m.v, axis=1, keepdims=True) + 1e-12)
print(f'\nNearest cards by cosine of v (C, seed 0; {elig.sum()} cards seen in >=5 drafts; |v| median '
      f'{np.median(np.linalg.norm(m.v[elig], axis=1)):.2f}):')
for q in ['Wild Mongrel', 'Cephalid Looter', 'Werebear', 'Squirrel Nest', 'Battle Screech']:
    if q not in name:
        print(' ', q, 'not found'); continue
    i = name.index(q)
    sims = V @ V[i]
    cand = [j for j in np.argsort(-sims) if j != i and elig[j]][:6]
    print(f'  {q} [{colors[i]}]: ' + ', '.join(f'{name[j]} [{colors[j]}] {sims[j]:.2f}' for j in cand))

# how much of v is explained by colour: mean cosine for same-colour vs no-shared-colour pairs
E = np.where(elig)[0]
same, diff = [], []
for a_ in range(len(E)):
    for b_ in range(a_ + 1, len(E)):
        i, j = E[a_], E[b_]
        ci, cj = set(colors[i]), set(colors[j])
        if not ci or not cj:
            continue
        (same if ci & cj else diff).append(float(V[i] @ V[j]))
print(f'mean cosine: pairs sharing a colour {np.mean(same):.3f} (n={len(same)}), no shared colour {np.mean(diff):.3f} (n={len(diff)})')
print(f'total time {time.time()-t0:.0f}s')
