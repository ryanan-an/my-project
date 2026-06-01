import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({
    'font.family': 'Arial',
    'mathtext.fontset': 'cm',
    'axes.edgecolor': 'none',
    'xtick.bottom': False,
    'ytick.left': False
})
fig, ax = plt.subplots(figsize=(10, 9))
ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis('off')
nodes = [
    {
        'y': 12,
        'label': 'Raw Multivariate\nTime-Series Data',
        'color': '#e6f7ff',
        'height': 1.2
    },
    {
        'y': 10,
        'label': '1. Handle Missing Values\nvia Linear Interpolation\n(<2% occurrence)',
        'color': '#f0f8ff',
        'height': 1.4
    },
    {
        'y': 7.8,
        'label': '2. Outlier Removal\nusing Inter-Quartile Range (IQR) Method',
        'color': '#f0f8ff',
        'height': 1.4
    },
    {
        'y': 5,
        'label': r'3. Min-Max Normalization' + '\n' + r'to [0, 1] for Stable Gradient Flow',
        'color': '#f0f8ff',
        'height': 1.4
    },
    {
        'y': 2.8,
        'label': '4. Sequence Creation\nSliding Windows (24–168h Look-back)\nto Predict Next 1–24h',
        'color': '#f0f8ff',
        'height': 1.4
    },
    {
        'y': 0.8,
        'label': '5. 80/20 Train/Test Split\n(Temporal Order Preserved to Avoid Leakage)',
        'color': '#e6f7ff',
        'height': 1.2
    }
]
for node in nodes:
    box = FancyBboxPatch(
        (2, node['y'] - node['height'] / 2),
        6,
        node['height'],
        boxstyle='round,pad=0.1',
        facecolor=node['color'],
        edgecolor='#4682b4',
        linewidth=1.5
    )
    ax.add_patch(box)
    ax.text(
        5, node['y'], node['label'],
        ha='center', va='center',
        fontsize=10, linespacing=1.6
    )
for i in range(len(nodes) - 1):
    y_start = nodes[i]['y'] - nodes[i]['height'] / 2
    y_end = nodes[i + 1]['y'] + nodes[i + 1]['height'] / 2
    arrow = FancyArrowPatch(
        (5, y_start), (5, y_end),
        arrowstyle='->,head_width=0.3,head_length=0.2',
        color='#4682b4',
        linewidth=1.5
    )
    ax.add_patch(arrow)
plt.tight_layout()
plt.savefig('Figure1.png', dpi=1200, bbox_inches='tight')
plt.show()