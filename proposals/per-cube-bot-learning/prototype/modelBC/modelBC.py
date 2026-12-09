"""Model B+C: cube trait weights + faded per-card adjustment + cube synergy vectors.

s_c = z_c + theta . phi(c, P, t) + w(t) b_c + v_c . m(P),   m(P) = sum_{p in P} v_p / (|P| + kappa)
w(t) = (T - t)/(T - 1), tau = 1 - w(t), T = 15. phi exactly as in modelB/modelB.py.

Modes: 'base', 'A' (b only), 'B+' (theta + b), 'B+C' (theta + b + v).
Same protocol as modelB / modelC: oldest 70% of drafts for tuning (live log-loss), newest 30% for testing.
Usage: python3 -I modelBC.py <data_dir>
"""
import collections, itertools, json, math, sys, time
import numpy as np

data_dir = sys.argv[1]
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
T = 15

oracles = sorted({o for e in ex for o in e['pack'] + e['pool'] + [e['pick']]})
idx = {o: i for i, o in enumerate(oracles)}
N = len(oracles)
name = [feat[o]['name'] for o in oracles]
is_rare = np.array([feat[o]['rarity'] in ('rare', 'mythic') for o in oracles])
colors = [''.join(sorted(feat[o]['colors'] or [])) for o in oracles]

FEATS = ['r_U', 'r_R', 'r_U*tau', 'r_R*tau', 'colorfit', 'colorfit*tau', 'creature', 'inst/sorc', 'land',
         'mv<=2', 'mv3-4', 'mv>=5', 'flashback', 'madness', 'threshold']
NF = len(FEATS)


def static(o):  # identical to modelB.static_feats
    f = feat[o]; typ = f['type'] or ''; text = f['text'] or ''; kw = f['keywords'] or []
    land = 'Land' in typ; mv = f['cmc'] or 0
    return dict(rU=float(f['rarity'] == 'uncommon'), rR=float(f['rarity'] in ('rare', 'mythic')),
                creature=float('Creature' in typ), instsorc=float('Instant' in typ or 'Sorcery' in typ), land=float(land),
                mv2=float(not land and mv <= 2), mv34=float(not land and 3 <= mv <= 4), mv5=float(not land and mv >= 5),
                fb=float('Flashback' in kw or 'Flashback' in text), mad=float('Madness' in kw or 'Madness' in text),
                thr=float('Threshold' in kw or 'Threshold' in text), colors=set(f['colors'] or []), land_flag=land)


SF = {o: static(o) for o in oracles}


def phi(o, pool_colored, t):
    s = SF[o]; tau = (t - 1) / (T - 1)
    if not pool_colored:
        fit = 0.0
    elif not s['colors']:
        fit = 1.0
    else:
        fit = sum(1 for cs in pool_colored if cs & s['colors']) / len(pool_colored)
    return [s['rU'], s['rR'], s['rU'] * tau, s['rR'] * tau, fit, fit * tau, s['creature'], s['instsorc'], s['land'],
            s['mv2'], s['mv34'], s['mv5'], s['fb'], s['mad'], s['thr']]


R = {}
for d in order:
    rows = []
    for e in by[d]:
        pc = [SF[o]['colors'] for o in e['pool'] if not SF[o]['land_flag'] and SF[o]['colors']]
        rows.append(dict(pack=np.array([idx[o] for o in e['pack']]), z=np.array(e['z'], dtype=float),
                         y=e['pack'].index(e['pick']), pool=np.array([idx[o] for o in e['pool']], dtype=int),
                         t=e['pickNum'], w=(T - e['pickNum']) / (T - 1),
                         phi=np.array([phi(o, pc, e['pickNum']) for o in e['pack']])))
    R[d] = rows

seen = collections.defaultdict(int); rarely = {}
for d in order:
    for k, r in enumerate(R[d]):
        rarely[(d, k)] = seen[r['pack'][r['y']]] <= 3
    for c in {c for r in R[d] for c in r['pack']}:
        seen[c] += 1


class Model:
    def __init__(self, mode, lr_t=0.03, l2_t=0.0, lr_b=0.8, l2_b=0.003, cap=3.0,
                 r=8, kappa=5.0, lr_v=1.0, l2_v=0.0, init=0.3, seed=0):
        self.mode = mode
        self.lr_t, self.l2_t, self.lr_b, self.l2_b, self.cap = lr_t, l2_t, lr_b, l2_b, cap
        self.kappa, self.lr_v, self.l2_v = kappa, lr_v, l2_v
        self.use_t = mode in ('B+', 'B+C'); self.use_b = mode in ('A', 'B+', 'B+C'); self.use_v = mode == 'B+C'
        if mode == 'A':
            self.lr_b, self.l2_b, self.cap = 0.4, 0.0, 3.0  # the earlier Model A
        self.theta = np.zeros(NF); self.b = np.zeros(N)
        self.v = np.random.default_rng(seed).normal(0, init, size=(N, r)) if self.use_v else None

    def _parts(self, r):
        s = r['z'].copy(); m = None
        if self.use_t:
            s += r['phi'] @ self.theta
        if self.use_b:
            s += r['w'] * self.b[r['pack']]
        if self.use_v:
            m = self.v[r['pool']].sum(0) / (len(r['pool']) + self.kappa)
            s += self.v[r['pack']] @ m
        return s, m

    def scores(self, r):
        return self._parts(r)[0]

    def update(self, r):
        if self.mode == 'base':
            return
        s, m = self._parts(r)
        p = np.exp(s - s.max()); p /= p.sum()
        g = p.copy(); g[r['y']] -= 1.0
        pack, pool = r['pack'], r['pool']
        if self.use_t:
            self.theta -= self.lr_t * (g @ r['phi'] + self.l2_t * self.theta)
        if self.use_v:
            vp = self.v[pack].copy(); denom = len(pool) + self.kappa
            g_pool = (g @ vp) / denom
            if len(pool):
                np.add.at(self.v, pool, -self.lr_v * (g_pool + self.l2_v * self.v[pool]))
            np.add.at(self.v, pack, -self.lr_v * (np.outer(g, m) + self.l2_v * vp))
        if self.use_b:
            np.add.at(self.b, pack, -self.lr_b * (r['w'] * g + self.l2_b * self.b[pack]))
            self.b[pack] = np.clip(self.b[pack], -self.cap, self.cap)


def pred(m, r):
    s = m.scores(r); p = np.exp(s - s.max()); p /= p.sum()
    return int(np.argmax(s)), -math.log(max(p[r['y']], 1e-12))


def live(drafts, m):
    out = []
    for d in drafts:
        out += [(d, k, *pred(m, r)) for k, r in enumerate(R[d])]
        for r in R[d]:
            m.update(r)
    return out


def frozen(m):
    for d in train_d:
        for r in R[d]:
            m.update(r)
    return [(d, k, *pred(m, r)) for d in test_d for k, r in enumerate(R[d])]


def summarize(rows_live, rows_frozen):
    ts = set(test_d); Tr = [x for x in rows_live if x[0] in ts]
    ex_ = lambda x: R[x[0]][x[1]]

    def agree(rows, lo=1, hi=15, f=None):
        sel = [x for x in rows if lo <= ex_(x)['t'] <= hi and (f is None or f(x))]
        return sum(x[2] == ex_(x)['y'] for x in sel) / len(sel)

    res = dict(live=agree(Tr), p13=agree(Tr, 1, 3), p48=agree(Tr, 4, 8), p915=agree(Tr, 9, 15),
               nll=float(np.mean([x[3] for x in Tr])), frozen=agree(rows_frozen),
               frozen_nll=float(np.mean([x[3] for x in rows_frozen])), rarely=agree(Tr, f=lambda x: rarely[(x[0], x[1])]))
    for lo, hi, key in [(1, 3, 'r13'), (4, 8, 'r48'), (9, 15, 'r915'), (1, 15, 'rall')]:
        sel = [x for x in Tr if lo <= ex_(x)['t'] <= hi and is_rare[ex_(x)['pack']].any()]
        res[key] = sum(is_rare[ex_(x)['pack'][x[2]]] for x in sel) / len(sel)
        res['h_' + key] = sum(is_rare[ex_(x)['pack'][ex_(x)['y']]] for x in sel) / len(sel)
    return res


t0 = time.time()
SEEDS = [0, 1, 2]
print(f'{len(ex)} picks, {len(order)} drafts, {N} cards; test drafts {len(test_d)} ({sum(len(R[d]) for d in test_d)} picks)')

res = {m: summarize(live(order, Model(m)), frozen(Model(m))) for m in ('base', 'A', 'B+')}
print(f"sanity: base {100*res['base']['live']:.1f}%  A {100*res['A']['live']:.1f}%  B+ {100*res['B+']['live']:.1f}% "
      f"(B+ frozen {100*res['B+']['frozen']:.1f}%)  expect 50.2 / 55.5 / 58.9 (59.3)")


def tune_nll(hp):
    return float(np.mean([np.mean([x[3] for x in live(train_d, Model('B+C', seed=s, **hp))]) for s in SEEDS]))


bplus_tune = float(np.mean([x[3] for x in live(train_d, Model('B+'))]))
grid = dict(r=[4, 8], kappa=[5.0, 10.0], lr_v=[0.1, 0.3, 1.0], l2_v=[0.0, 0.01], init=[0.1, 0.3], lr_b=[0.4, 0.8])
best = None
for vals in itertools.product(*grid.values()):
    hp = dict(zip(grid.keys(), vals))
    nl = tune_nll(hp)
    if best is None or nl < best[0]:
        best = (nl, hp)
hp = best[1]
print(f'B+C chosen {hp}: tuning log-loss {best[0]:.4f} (B+ on tuning drafts {bplus_tune:.4f})  [{time.time()-t0:.0f}s]')

runs = [summarize(live(order, Model('B+C', seed=s, **hp)), frozen(Model('B+C', seed=s, **hp))) for s in SEEDS]

rows = [('live', 'Agreement, live', 1), ('p13', '  picks 1-3', 1), ('p48', '  picks 4-8', 1), ('p915', '  picks 9-15', 1),
        ('nll', 'Log-loss, live', 0), ('frozen', 'Agreement, frozen', 1), ('frozen_nll', 'Log-loss, frozen', 0),
        ('r13', 'Rare rate picks 1-3', 1), ('r48', 'Rare rate picks 4-8', 1), ('r915', 'Rare rate picks 9-15', 1),
        ('rall', 'Rare rate all', 1), ('rarely', 'Rarely-seen agreement (n=23)', 1)]
f = lambda v, pct: f'{100*v:.1f}%' if pct else f'{v:.3f}'
print('\n| Metric (test drafts) | Human | Base | A | B+ | B+C (mean [min-max], 3 seeds) |\n|---|---|---|---|---|---|')
for k, lab, pct in rows:
    vs = [r_[k] for r_ in runs]
    hum = f(res['base']['h_' + k], 1) if k.startswith('r') and k != 'rarely' else ''
    print(f"| {lab} | {hum} | {f(res['base'][k], pct)} | {f(res['A'][k], pct)} | {f(res['B+'][k], pct)} | "
          f"{f(np.mean(vs), pct)} [{f(min(vs), pct)}-{f(max(vs), pct)}] |")

# ---- interpretation (seed 0, trained live over all drafts) ----
mB = Model('B+'); live(order, mB)
mC = Model('B+C', seed=0, **hp); live(order, mC)
print('\ntheta: B+ vs B+C')
for n_, a, b_ in zip(FEATS, mB.theta, mC.theta):
    print(f'  {n_:<13} {a:+.2f}  {b_:+.2f}')
cnt = collections.Counter(c for d in order for c in {c for r in R[d] for c in r['pack']})
elig = np.array([cnt[i] >= 5 for i in range(N)])
V = mC.v / (np.linalg.norm(mC.v, axis=1, keepdims=True) + 1e-12)
print('\nnearest cards by cosine of v (B+C, seed 0):')
for q in ['Wild Mongrel', 'Cephalid Looter', 'Werebear', 'Squirrel Nest', 'Battle Screech']:
    i = name.index(q); sims = V @ V[i]
    nb = [j for j in np.argsort(-sims) if j != i and elig[j]][:6]
    print(f'  {q} [{colors[i]}]: ' + ', '.join(f'{name[j]} [{colors[j]}] {sims[j]:.2f}' for j in nb))
E = np.where(elig)[0]; same, diff = [], []
for a in range(len(E)):
    for b_ in range(a + 1, len(E)):
        ci, cj = set(colors[E[a]]), set(colors[E[b_]])
        if ci and cj:
            (same if ci & cj else diff).append(float(V[E[a]] @ V[E[b_]]))
print(f'mean cosine: sharing a colour {np.mean(same):.3f}, no shared colour {np.mean(diff):.3f} '
      f'(Model C without traits: 0.241 / -0.076)')
print(f'|v| median {np.median(np.linalg.norm(mC.v[elig], axis=1)):.2f}; total time {time.time()-t0:.0f}s')
