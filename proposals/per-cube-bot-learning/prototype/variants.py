"""Compare variants of the per-cube adjustment. Tuning uses only the first 70% of drafts (live simulation);
results reported on (a) live simulation over the newest 30% and (b) held-out training on the oldest 70%.
Usage: python3 -I variants.py <data_dir>
"""
import json, math, sys, itertools, collections

data_dir = sys.argv[1]
ex = json.load(open(f'{data_dir}/examples.json'))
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


def softmax(xs):
    m = max(xs); es = [math.exp(x - m) for x in xs]; s = sum(es)
    return [x / s for x in es]


def phase(e, kind):
    if kind == 'flat':
        return 0
    p = e['pickNum']
    return 0 if p <= 5 else (1 if p <= 10 else 2)


class L:
    def __init__(self, lr, l2, cap, k, kind, fade):
        self.lr, self.l2, self.cap, self.k, self.kind, self.fade = lr, l2, cap, k, kind, fade
        self.b = collections.defaultdict(float); self.n = 0

    def w(self, e):
        a = 1.0 if self.k == 0 else self.n / (self.n + self.k)
        if self.fade:  # linearly fade the adjustment from pick 1 (full) to pick 15 (zero)
            a *= max(0.0, (15 - e['pickNum']) / 14)
        return a

    def scores(self, e, a):
        ph = phase(e, self.kind)
        return [z + a * self.b[(c, ph)] for z, c in zip(e['z'], e['pack'])]

    def update(self, e):
        ph = phase(e, self.kind)
        a = max(self.w(e), 1e-3) if self.fade else 1.0
        p = softmax(self.scores(e, a))
        for c, pj in zip(e['pack'], p):
            key = (c, ph)
            g = a * (pj - (1.0 if c == e['pick'] else 0.0)) + self.l2 * self.b[key]
            self.b[key] = max(-self.cap, min(self.cap, self.b[key] - self.lr * g))
        self.n += 1


def metrics(e, s):
    p = softmax(s); i = e['pack'].index(e['pick'])
    return (1 if max(range(len(p)), key=p.__getitem__) == i else 0), -math.log(max(p[i], 1e-12))


def live(drafts, hp, learner=None):
    m = learner or L(**hp); out = []
    for d in drafts:
        for e in by[d]:
            out.append((metrics(e, e['z']), metrics(e, m.scores(e, m.w(e))), e['pickNum']))
        for e in by[d]:
            m.update(e)
    return out, m


def agg(rows, lo=1, hi=99):
    r = [x for x in rows if lo <= x[2] <= hi]; n = len(r)
    return (sum(x[0][0] for x in r) / n, sum(x[1][0] for x in r) / n, sum(x[0][1] for x in r) / n, sum(x[1][1] for x in r) / n, n)


def show(label, a):
    print(f'  {label:<16} top-1 {100*a[0]:.1f}% -> {100*a[1]:.1f}%   log-loss {a[2]:.3f} -> {a[3]:.3f}   (n={a[4]})')


grid = dict(lr=[0.02, 0.05, 0.1, 0.2, 0.4], l2=[0.0, 0.01, 0.03], cap=[1.0, 2.0, 3.0], k=[0, 100, 300])
for kind, fade in [('flat', False), ('flat', True), ('phase', False), ('phase', True)]:
    best = None
    for vals in itertools.product(*grid.values()):
        hp = dict(zip(grid.keys(), vals), kind=kind, fade=fade)
        rows, _ = live(train_d, hp)
        a = agg(rows)
        if best is None or a[3] < best[0]:
            best = (a[3], hp)
    hp = best[1]
    print(f"\n== {kind} adjustments{' + fade' if fade else ''}: {dict((k, hp[k]) for k in grid)}")
    # live over all drafts, report the newest 30% (never used for tuning)
    rows, _ = live(order, hp)
    test_rows = rows[sum(len(by[d]) for d in train_d):]
    show('live, newest 30%', agg(test_rows))
    for lo, hi in [(1, 3), (4, 8), (9, 15)]:
        show(f'  picks {lo}-{hi}', agg(test_rows, lo, hi))
    # held-out: learn from oldest 70% once (like backfill), freeze, test on newest 30%
    m = L(**hp)
    for d in train_d:
        for e in by[d]:
            m.update(e)
    ho = [(metrics(e, e['z']), metrics(e, m.scores(e, m.w(e))), e['pickNum']) for d in test_d for e in by[d]]
    show('frozen, newest 30%', agg(ho))
