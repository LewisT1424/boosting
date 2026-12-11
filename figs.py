"""
Draws the two figures for the article.

Figure 1 - a diagram of level-wise vs leaf-wise tree growth (no data needed).
Figure 2 - test AUC against tree size on small data, from bench_overfit.csv.

Run bench.py first, so bench_overfit.csv exists in this folder.
Outputs: fig1_growth_policies.png and fig2_leaves_auc.png
"""
import pandas as pd
import matplotlib.pyplot as plt

# Shared style: no top/right borders, grey axes, so the data stands out
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666'})
INK, INK2 = '#191919', '#666666'   # dark text for titles, grey for secondary text

# One fixed colour per model, so it is the same model in every chart
C = {'XGBoost depth-wise': '#257de0',               # blue
     'LightGBM leaf-wise': '#f47230',               # orange
     'LightGBM leaf-wise + max_depth': '#00b894'}   # green


# ---------------------------------------------------------------------------
# Figure 1: growth policies diagram
# ---------------------------------------------------------------------------
def node(ax, x, y, label, split):
    """Draw one tree node: a filled blue circle if it was split, a white circle if it is a leaf."""
    col = '#257de0' if split else '#ffffff'
    ax.add_patch(plt.Circle((x, y), 0.32, facecolor=col,
                            edgecolor='#257de0' if split else '#9c9c9c', lw=1.5, zorder=3))
    if label:
        ax.text(x, y, label, ha='center', va='center',
                color='white' if split else INK2, fontsize=9, zorder=4, weight='bold')


def edge(ax, a, b):
    """Draw a grey line from point a to point b, behind the nodes (zorder=1)."""
    ax.plot([a[0], b[0]], [a[1], b[1]], color='#9c9c9c', lw=1.2, zorder=1)


fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

# Left: level-wise. Nodes 1-7 are split level by level, giving a balanced tree
# with 8 leaves. pos maps each split node's number to its (x, y) position.
ax = axes[0]
pos = {1: (4, 3), 2: (2, 2), 3: (6, 2), 4: (1, 1), 5: (3, 1), 6: (5, 1), 7: (7, 1)}
leaves = [(x, 0) for x in [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]]
for p, c in [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]:
    edge(ax, pos[p], pos[c])                        # split node -> split node
for i, c in enumerate([4, 4, 5, 5, 6, 6, 7, 7]):
    edge(ax, pos[c], leaves[i])                     # bottom split nodes -> their two leaves
for k, v in pos.items():
    node(ax, *v, str(k), True)
for leaf in leaves:
    node(ax, *leaf, '', False)
ax.set_title('Level-wise (XGBoost default)\nsplits every node on a level, 7 splits',
             loc='left', fontsize=10, color=INK)

# Right: leaf-wise. Each split goes to whichever leaf reduces the loss most,
# so the tree grows deep on one side. kids lists each split node's two children:
# an int is another split node, an (x, y) tuple is a leaf at that position.
ax = axes[1]
pos = {1: (5, 3), 2: (3, 2), 3: (1.5, 1), 4: (4.5, 1), 5: (3.5, 0), 6: (5.5, 0), 7: (5, -1)}
kids = {1: [2, (7, 2)], 2: [3, 4], 3: [(0.8, 0), (2.2, 0)], 4: [5, 6], 5: [(2.9, -1), (3.9, -1)],
        6: [7, (6.2, -1)], 7: [(4.5, -2), (5.5, -2)]}
for p, cs in kids.items():
    for c in cs:
        q = pos[c] if isinstance(c, int) else c
        edge(ax, pos[p], q)
        if not isinstance(c, int):
            node(ax, *c, '', False)                 # draw the leaf
for k, v in pos.items():
    node(ax, *v, str(k), True)
ax.set_title('Leaf-wise (LightGBM default)\nsplits the best leaf anywhere, 7 splits',
             loc='left', fontsize=10, color=INK)

# Same scale on both panels, no axes: it's a diagram, not a chart
for ax in axes:
    ax.set_xlim(-0.2, 8.2); ax.set_ylim(-2.6, 3.6); ax.set_aspect('equal'); ax.axis('off')
fig.text(0.01, 0.01, 'Blue = split node (number = order it was split). White = leaf. '
                     'Same 7-split budget, different shapes.', fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig('fig1_growth_policies.png', dpi=200, bbox_inches='tight')


# ---------------------------------------------------------------------------
# Figure 2: test AUC vs number of leaves on small data
# ---------------------------------------------------------------------------
d = pd.read_csv('bench_overfit.csv')
fig, ax = plt.subplots(figsize=(7, 4))

# One line per model; white marker edges keep overlapping points readable
for name, g in d.groupby('model'):
    ax.plot(g.leaves, g.test_auc, marker='o', ms=6, lw=2, color=C[name], label=name,
            markeredgecolor='white', markeredgewidth=1.5)

# Label LightGBM's best point, found from the data rather than hard-coded
best = d[d.model == 'LightGBM leaf-wise'].sort_values('test_auc').iloc[-1]
ax.annotate(f'peak at {int(best.leaves)} leaves', (best.leaves, best.test_auc), xytext=(8, 6),
            textcoords='offset points', fontsize=8, color=INK2)

# Leaf counts double each step, so a log2 axis spaces them evenly
ticks = [4, 8, 16, 32, 64, 128, 256, 512]
ax.set_xscale('log', base=2)
ax.set_xticks(ticks, ticks)
ax.set_ylim(0.895, 0.962)
ax.set_xlabel('Maximum leaves per tree (XGBoost: 2^max_depth)')
ax.set_ylabel('Test ROC AUC')
ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.set_title('Leaf-wise trees learn more per leaf, then start to overfit (2,500 training rows)',
             loc='left', fontsize=10, color=INK)
fig.tight_layout()
fig.savefig('fig2_leaves_auc.png', dpi=200, bbox_inches='tight')