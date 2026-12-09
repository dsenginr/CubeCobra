import sys
src = open('modelc.py').read().split('SEEDS = [0, 1, 2]')[0]
exec(src)
SEEDS = [0, 1, 2]
print('C, tuning-drafts live log-loss (mean of 3 seeds) | test live agreement | test live log-loss')
for r_ in (8, 16):
    for lr_v in (1.0, 2.0):
        for init in (0.3, 0.6):
            hp = dict(r=r_, kappa=5.0, lr_v=lr_v, l2_v=0.0, init=init)
            tune = np.mean([mean_nll(live(train_d, Model('C', seed=s, **hp))) for s in SEEDS])
            full = [live(order, Model('C', seed=s, **hp)) for s in SEEDS]
            ag = np.mean([agree(test_rows(f))[0] for f in full]); nl = np.mean([mean_nll(test_rows(f)) for f in full])
            print(f'  {hp}  tune {tune:.4f} | test {100*ag:.1f}% | {nl:.3f}')
