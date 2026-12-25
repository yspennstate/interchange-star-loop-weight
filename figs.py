"""Exact law of the interchange process on K_{1,d} (d <= 6) by uniformisation, checks, and figures.
The centre is point 0. Run: python figs.py"""
import itertools, math, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = pathlib.Path(__file__).parent
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'text.color': 'black',
                     'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
                     'lines.linewidth': 1.4, 'savefig.bbox': 'tight'})
STYLE = ['-', '--', '-.', ':']


def group(d):
    perms = list(itertools.permutations(range(d + 1)))
    index = {p: i for i, p in enumerate(perms)}
    moves = []
    for x in range(1, d + 1):
        swap = {0: x, x: 0}
        moves.append(np.array([index[tuple(swap.get(v, v) for v in p)] for p in perms]))
    cyc, same_ox, same_xy = [], [], []
    for p in perms:
        label, c = [None] * (d + 1), 0
        for v in range(d + 1):
            if label[v] is None:
                w = v
                while label[w] is None:
                    label[w], w = c, p[w]
                c += 1
        cyc.append(c)
        same_ox.append(label[0] == label[1])
        same_xy.append(d >= 2 and label[1] == label[2])
    return perms, moves, np.array(cyc), np.array(same_ox), np.array(same_xy)


def law(size, moves, edges, t):
    """Law at time t when only the listed edges (indices into moves) carry clocks."""
    start = np.zeros(size)
    start[0] = 1.0
    if not edges:
        return start
    rate = len(edges) * t
    term, total, weight, mass, k = start, np.zeros(size), math.exp(-rate), 0.0, 0
    while mass < 1 - 1e-15 and k < 2000:
        total += weight * term
        mass += weight
        k += 1
        weight *= rate / k
        term = sum(term[moves[e]] for e in edges) / len(edges)
    return total / total.sum()


def probs(prob, cyc, same_ox, same_xy, theta):
    w = prob * theta ** cyc
    return w[same_ox].sum() / w.sum(), w[same_xy].sum() / w.sum()


G = {d: group(d) for d in range(1, 7)}


def P(d, t, theta):
    perms, moves, cyc, ox, xy = G[d]
    return probs(law(len(perms), moves, list(range(d)), t), cyc, ox, xy, theta)


# check against the closed formulas for d = 1 and d = 2
err = 0.0
for t in (0.2, 0.9, 2.5):
    q = math.exp(-t)
    I, A = (1 + 2*q + 2*q**3 + q**4) / 6, (1 + q) * (1 - q**3) / 6
    B, C = (1 - q)**3 * (1 + q) / 6, (1 - q) * (1 - q**3) / 6
    for th in (0.3, 1.0, 2.0, 5.0):
        err = max(err, abs(P(1, t, th)[0] - (1 - q*q) / (1 - q*q + th * (1 + q*q))))
        den = I*th*th + (2*A + B)*th + 2*C
        ox, xy = P(2, t, th)
        err = max(err, abs(ox - (th*A + 2*C) / den), abs(xy - (th*B + 2*C) / den))
print('closed formulas d=1,2: max error %.1e' % err)

# strict decrease in theta on a grid
thetas = np.exp(np.linspace(math.log(0.05), math.log(20), 60))
worst = -1.0
for d in range(1, 7):
    for t in (0.1, 0.5, 1.0, 2.0, 4.0):
        perms, moves, cyc, ox, xy = G[d]
        pr = law(len(perms), moves, list(range(d)), t)
        vals = np.array([probs(pr, cyc, ox, xy, th) for th in thetas])
        cols = [0] + ([1] if d >= 2 else [])
        worst = max(worst, max(np.diff(vals[:, c]).max() for c in cols))
print('largest increment along the theta grid, d<=6: %.3e (negative means strictly decreasing)' % worst)

# monotonicity in t, for the open problem
ts = np.linspace(0.02, 8, 200)
low = 1.0
for d in range(1, 7):
    for th in (0.1, 0.5, 1.0, 2.0, 8.0):
        v = np.array([P(d, t, th) for t in ts[::4]])
        low = min(low, np.diff(v[:, 0]).min(), np.diff(v[:, 1]).min() if d >= 2 else 1.0)
print('smallest increment along the t grid: %.3e' % low)

NAMES = [r'$\mathbb{P}_\theta(o\sim x)$', r'$\mathbb{P}_\theta(x\sim y)$']
d = 5
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
grid = np.linspace(0.05, 8, 80)
for k, t in enumerate((0.25, 0.5, 1.0, 2.0)):
    perms, moves, cyc, ox, xy = G[d]
    pr = law(len(perms), moves, list(range(d)), t)
    vals = np.array([probs(pr, cyc, ox, xy, th) for th in grid])
    for c in (0, 1):
        ax[c].plot(grid, vals[:, c], STYLE[k], label=r'$t=%g$' % t)
for c in (0, 1):
    ax[c].set_xlabel(r'$\theta$')
    ax[c].set_title(NAMES[c], color='black')
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(here / 'fig_theta.pdf')

fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
for k, th in enumerate((0.5, 1.0, 2.0, 4.0)):
    vals = np.array([P(d, t, th) for t in np.linspace(0, 5, 60)])
    for c in (0, 1):
        ax[c].plot(np.linspace(0, 5, 60), vals[:, c], STYLE[k], label=r'$\theta=%g$' % th)
for c in (0, 1):
    ax[c].set_xlabel(r'$t$')
    ax[c].set_title(NAMES[c], color='black')
fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.02))
fig.tight_layout()
fig.savefig(here / 'fig_time.pdf')

fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
for c in (0, 1):
    ds = list(range(1 if c == 0 else 2, 7))
    for k, (th, mark) in enumerate(((1.0, 'o'), (2.0, 's'))):
        ax[c].plot(ds, [P(m, 1.0, th)[c] for m in ds], STYLE[k], marker=mark, ms=4, label=r'$\theta=%g$' % th)
    ax[c].set_xlabel(r'$d$')
    ax[c].set_title(NAMES[c], color='black')
    ax[c].set_xticks(ds)
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(here / 'fig_d.pdf')

# law of the number N of rung edges under P_theta, by inclusion-exclusion over sub-stars
d, t = 6, 0.5
perms, moves, cyc, ox, xy = G[d]
q, p = math.exp(-t), 1 - math.exp(-t)
full = {B: law(len(perms), moves, list(B), t) for n in range(d + 1) for B in itertools.combinations(range(d), n)}
given = []  # law of sigma given that exactly the first n edges have rung
for n in range(d + 1):
    R = tuple(range(n))
    mu = sum((-q) ** (n - m) * full[B] for m in range(n + 1) for B in itertools.combinations(R, m)) / p ** n
    given.append(mu)
    assert abs(mu.sum() - 1) < 1e-8, mu.sum()
spread = 0.0
for n in range(d + 1):
    by_type = {}
    for i, perm in enumerate(perms):
        if any(perm[v] != v for v in range(n + 1, d + 1)):
            continue
        seen, lengths = set(), []
        for v in range(n + 1):
            if v not in seen:
                w, l = v, 0
                while w not in seen:
                    seen.add(w)
                    w, l = perm[w], l + 1
                lengths.append(l)
        by_type.setdefault(tuple(sorted(lengths)), []).append(given[n][i])
    spread = max(spread, max(max(v) - min(v) for v in by_type.values()))
print('Proposition 2 check: largest spread within a cycle type %.1e' % spread)
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for k, th in enumerate((0.5, 1.0, 2.0, 4.0)):
    weights = np.array([math.comb(d, n) * p**n * q**(d - n) * (given[n] * th ** cyc).sum() for n in range(d + 1)])
    pi = weights / weights.sum()
    print('rung law: theta %g, mean number of rung edges %.3f' % (th, (pi * np.arange(d + 1)).sum()))
    ax.plot(range(d + 1), pi, STYLE[k], marker='o', ms=3, label=r'$\theta=%g$' % th)
ax.set_xlabel(r'number $n$ of edges that have rung')
ax.set_ylabel(r'$\pi_\theta(n)$')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(here / 'fig_rung.pdf')
print('figures written')
