"""Model B / B+ evaluation: cube-level card-trait weights (theta) plus optional faded per-card adjustment (b).

s_c = z_c + theta . phi(c, P, t) + w(t) * b_c       w(t) = (T - t)/(T - 1), tau = (t - 1)/(T - 1), T = 15

phi(c, P, t):
  r_U, r_R, r_U*tau, r_R*tau             (mythic counted as rare; common is the reference)
  f, f*tau                               color fit: share of P's colored nonland cards sharing >=1 color with c;
                                         0 if P has no colored nonland cards; colorless c -> 1 when P has colored cards
  creature, instant/sorcery, land        type indicators (other = reference)
  mv<=2, mv3-4, mv>=5                    mana-value buckets (lands excluded: all 0 for lands)
  flashback, madness, threshold          mechanic tags from keywords/oracle text

Online SGD, one step per human pick, after each draft has been predicted (live).
Usage: python3 -I modelB.py <data_dir>
"""
import collections, itertools, json, math, sys, time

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

FEATS = ['r_U', 'r_R', 'r_U*tau', 'r_R*tau', 'colorfit', 'colorfit*tau', 'creature', 'inst/sorc', 'land',
         'mv<=2', 'mv3-4', 'mv>=5', 'flashback', 'madness', 'threshold']
NF = len(FEATS)


def is_rare(o):
    return feat[o]['rarity'] in ('rare', 'mythic')


def static_feats(o):
    f = feat[o]
    typ = f['type'] or ''
    text = f['text'] or ''
    kw = f['keywords'] or []
    land = 'Land' in typ
    mv = f['cmc'] or 0
    return dict(
        rU=1.0 if f['rarity'] == 'uncommon' else 0.0,
        rR=1.0 if f['rarity'] in ('rare', 'mythic') else 0.0,
        creature=1.0 if 'Creature' in typ else 0.0,
        instsorc=1.0 if ('Instant' in typ or 'Sorcery' in typ) else 0.0,
        land=1.0 if land else 0.0,
        mv2=1.0 if (not land and mv <= 2) else 0.0,
        mv34=1.0 if (not land and 3 <= mv <= 4) else 0.0,
        mv5=1.0 if (not land and mv >= 5) else 0.0,
        fb=1.0 if ('Flashback' in kw or 'Flashback' in text) else 0.0,
        mad=1.0 if ('Madness' in kw or 'Madness' in text) else 0.0,
        thr=1.0 if ('Threshold' in kw or 'Threshold' in text) else 0.0,
        colors=set(f['colors'] or []),
        land_flag=land,
    )


SF = {o: static_feats(o) for o in feat}


def phi(o, pool_colored, t):
    s = SF[o]
    tau = (t - 1) / (T - 1)
    if not pool_colored:
        fit = 0.0
    elif not s['colors']:
        fit = 1.0
    else:
        fit = sum(1 for cs in pool_colored if cs & s['colors']) / len(pool_colored)
    return [s['rU'], s['rR'], s['rU'] * tau, s['rR'] * tau, fit, fit * tau, s['creature'], s['instsorc'], s['land'],
            s['mv2'], s['mv34'], s['mv5'], s['fb'], s['mad'], s['thr']]


# precompute phi for every pack card of every example
for e in ex:
    pool_colored = [SF[o]['colors'] for o in e['pool'] if not SF[o]['land_flag'] and SF[o]['colors']]
    e['phi'] = [phi(o, pool_colored, e['pickNum']) for o in e['pack']]
    e['yi'] = e['pack'].index(e['pick'])
    e['w'] = (T - e['pickNum']) / (T - 1)

# "rarely seen": number of earlier drafts in which the picked card had appeared in a (human) pack
seen_drafts = collections.defaultdict(int)
for d in order:
    for e in by[d]:
        e['seen_before'] = seen_drafts[e['pick']]
    for o in {o for e in by[d] for o in e['pack']}:
        seen_drafts[o] += 1


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [x / s for x in es]


class Model:
    """kind: 'base' | 'A' | 'B' | 'B+'"""

    def __init__(self, kind, lr_t=0.0, l2_t=0.0, lr_b=0.0, l2_b=0.0, cap=3.0):
        self.kind, self.lr_t, self.l2_t, self.lr_b, self.l2_b, self.cap = kind, lr_t, l2_t, lr_b, l2_b, cap
        self.theta = [0.0] * NF
        self.b = collections.defaultdict(float)
        self.use_t = kind in ('B', 'B+')
        self.use_b = kind in ('A', 'B+')

    def scores(self, e):
        out = []
        th, b, w = self.theta, self.b, e['w']
        for z, o, f in zip(e['z'], e['pack'], e['phi']):
            s = z
            if self.use_t:
                s += sum(a * x for a, x in zip(th, f))
            if self.use_b:
                s += w * b[o]
            out.append(s)
        return out

    def update(self, e):
        if self.kind == 'base':
            return
        p = softmax(self.scores(e))
        g = [pj - (1.0 if j == e['yi'] else 0.0) for j, pj in enumerate(p)]
        if self.use_t:
            grad = [0.0] * NF
            for gj, f in zip(g, e['phi']):
                if gj:
                    for k in range(NF):
                        grad[k] += gj * f[k]
            self.theta = [a - self.lr_t * (gk + self.l2_t * a) for a, gk in zip(self.theta, grad)]
        if self.use_b:
            w = e['w']
            for gj, o in zip(g, e['pack']):
                v = self.b[o] - self.lr_b * (w * gj + self.l2_b * self.b[o])
                self.b[o] = max(-self.cap, min(self.cap, v))


def evaluate_example(e, s):
    p = softmax(s)
    top = max(range(len(p)), key=p.__getitem__)
    return dict(hit=1 if top == e['yi'] else 0, nll=-math.log(max(p[e['yi']], 1e-12)), top=e['pack'][top])


def live(drafts, m):
    rows = []
    for d in drafts:
        for e in by[d]:
            rows.append((e, evaluate_example(e, m.scores(e))))
        for e in by[d]:
            m.update(e)
    return rows


def frozen(m):
    for d in train_d:
        for e in by[d]:
            m.update(e)
    return [(e, evaluate_example(e, m.scores(e))) for d in test_d for e in by[d]]


def acc(rows, lo=1, hi=99):
    r = [x for x in rows if lo <= x[0]['pickNum'] <= hi]
    return sum(x[1]['hit'] for x in r) / len(r), len(r)


def nll(rows):
    return sum(x[1]['nll'] for x in rows) / len(rows)


# ---------------- hyperparameter tuning (live on tuning drafts only) ----------------
t0 = time.time()
grids = {
    'A': dict(lr_b=[0.4], l2_b=[0.0], cap=[3.0]),  # fixed: reproduce the earlier Model A
    'B': dict(lr_t=[0.003, 0.01, 0.03, 0.1, 0.3], l2_t=[0.0, 0.001, 0.01]),
    'B+': dict(lr_t=[0.01, 0.03, 0.1], l2_t=[0.0, 0.001], lr_b=[0.2, 0.4, 0.8, 1.2, 1.6], l2_b=[0.003, 0.01, 0.03, 0.1], cap=[2.0, 3.0]),
}
chosen = {}
for kind, grid in grids.items():
    best = None
    for vals in itertools.product(*grid.values()):
        hp = dict(zip(grid.keys(), vals))
        rows = live(train_d, Model(kind, **hp))
        loss = nll(rows)
        if best is None or loss < best[0]:
            best = (loss, hp)
    chosen[kind] = best[1]
    print(f'{kind}: tuned {best[1]}  (tuning log-loss {best[0]:.4f})  [{time.time()-t0:.0f}s]')

# ---------------- evaluation ----------------
ntrain_picks = sum(len(by[d]) for d in train_d)
results, live_models = {}, {}
for kind in ['base', 'A', 'B', 'B+']:
    hp = chosen.get(kind, {})
    m = Model(kind, **hp)
    rows = live(order, m)
    live_models[kind] = m
    test_rows = rows[ntrain_picks:]
    fr = frozen(Model(kind, **hp))
    results[kind] = dict(test_rows=test_rows, frozen=fr)

print(f"\ntest drafts {len(test_d)}, test picks {len(results['base']['test_rows'])}")


def pct(x):
    return f'{100*x:5.1f}%'


lines = []
hdr = f"{'metric':<34}" + ''.join(f'{k:>9}' for k in ['Base', 'A', 'B', 'B+'])
lines.append(hdr)
keys = ['base', 'A', 'B', 'B+']
lines.append(f"{'live agreement, all':<34}" + ''.join(f'{pct(acc(results[k]["test_rows"])[0]):>9}' for k in keys))
for lo, hi in [(1, 3), (4, 8), (9, 15)]:
    lines.append(f"{'  picks %d-%d' % (lo, hi):<34}" + ''.join(f'{pct(acc(results[k]["test_rows"], lo, hi)[0]):>9}' for k in keys))
lines.append(f"{'live log-loss':<34}" + ''.join(f'{nll(results[k]["test_rows"]):>9.3f}' for k in keys))
lines.append(f"{'frozen agreement, all':<34}" + ''.join(f'{pct(acc(results[k]["frozen"])[0]):>9}' for k in keys))
lines.append(f"{'frozen log-loss':<34}" + ''.join(f'{nll(results[k]["frozen"]):>9.3f}' for k in keys))


# rare-rate match: packs with >=1 rare
def rare_rates(rows, lo=1, hi=99):
    r = [x for x in rows if lo <= x[0]['pickNum'] <= hi and any(is_rare(o) for o in x[0]['pack'])]
    human = sum(is_rare(x[0]['pick']) for x in r) / len(r)
    bot = sum(is_rare(x[1]['top']) for x in r) / len(r)
    return human, bot, len(r)


for lo, hi, lbl in [(1, 99, 'all'), (1, 3, 'picks 1-3'), (4, 8, 'picks 4-8'), (9, 15, 'picks 9-15')]:
    h, _, n = rare_rates(results['base']['test_rows'], lo, hi)
    lines.append(f"{'rare rate ' + lbl + ' (human %s, n=%d)' % (pct(h).strip(), n):<34}"[:34].ljust(34)
                 + ''.join(f'{pct(rare_rates(results[k]["test_rows"], lo, hi)[1]):>9}' for k in keys))


def rare_seen(rows, maxseen=3):
    r = [x for x in rows if x[0]['seen_before'] <= maxseen]
    return sum(x[1]['hit'] for x in r) / len(r), len(r)


n_rs = rare_seen(results['base']['test_rows'])[1]
lines.append(f"{'rarely seen picks (<=3 drafts, n=%d)' % n_rs:<34}"[:34].ljust(34)
             + ''.join(f'{pct(rare_seen(results[k]["test_rows"])[0]):>9}' for k in keys))
print('\n'.join(lines)); print('rarely seen n =', n_rs)

# human rare rates, printed separately in full
print('\nHuman rare rate (test, packs with a rare):')
for lo, hi, lbl in [(1, 99, 'all'), (1, 3, 'picks 1-3'), (4, 8, 'picks 4-8'), (9, 15, 'picks 9-15')]:
    h, _, n = rare_rates(results['base']['test_rows'], lo, hi)
    print(f'  {lbl:<11} {pct(h)}  (n={n})')

# ---------------- interpretability: final live models over all drafts ----------------
for kind in ['B', 'B+']:
    m = live_models[kind]
    print(f'\ntheta, {kind} (trained live over all {len(order)} drafts):')
    for name, v in zip(FEATS, m.theta):
        print(f'  {name:<14} {v:+.3f}')
mb = live_models['B+'].b
items = sorted(mb.items(), key=lambda kv: kv[1])
print('\nB+ per-card b, top 8:')
for o, v in items[::-1][:8]:
    print(f"  {v:+.2f}  {feat[o]['name']} ({feat[o]['rarity']})")
print('B+ per-card b, bottom 8:')
for o, v in items[:8]:
    print(f"  {v:+.2f}  {feat[o]['name']} ({feat[o]['rarity']})")
print(f'\ntotal time {time.time()-t0:.0f}s')
json.dump({'chosen': chosen, 'theta_B': dict(zip(FEATS, live_models['B'].theta)),
           'theta_Bplus': dict(zip(FEATS, live_models['B+'].theta)),
           'b_Bplus': {feat[o]['name']: round(v, 3) for o, v in items[::-1]}},
          open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'modelB_results.json'), 'w'), indent=1)
