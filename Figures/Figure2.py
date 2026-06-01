import matplotlib.pyplot as plt
import matplotlib.patches as patches
def draw_architecture():
    fig, ax = plt.subplots(figsize=(8, 11))
    layers = [
        ("Input Sequence", "Multivariate Time Series (T x 1)"),
        ("First Conv1D Layer", "32 Filters, Kernel=3, ReLU"),
        ("First Max-Pooling", "Pool Size=2"),
        ("Second Conv1D Layer", "64 Filters, Kernel=3, ReLU"),
        ("Second Max-Pooling", "Pool Size=2"),
        ("Reshape", "Flatten temporal features for LSTM"),
        ("First LSTM Layer", "64 Units, Tanh/Sigmoid gates"),
        ("Dropout Layer", "Rate = 0.3"),
        ("Second LSTM Layer", "32 Units, Returns final hidden state"),
        ("Output Layer (Dense)", "1 Unit, Linear activation for power prediction")
    ]

    x_pos = 0.5
    y_pos = 0.95
    box_width = 0.65
    box_height = 0.06
    spacing = 0.09

    for i, (name, detail) in enumerate(layers):
        rect = patches.FancyBboxPatch(
            (x_pos - box_width / 2, y_pos - box_height / 2),
            box_width, box_height,
            boxstyle="round,pad=0.01",
            linewidth=1.2, edgecolor='black', facecolor='white'
        )
        ax.add_patch(rect)
        ax.text(x_pos, y_pos + 0.01, name,
                fontsize=11, fontweight='bold', va='center', ha='center')
        ax.text(x_pos, y_pos - 0.015, detail,
                fontsize=9, va='center', ha='center', color='#333333')
        if i < len(layers) - 1:
            arrow_start_y = y_pos - box_height / 2
            arrow_length = -(spacing - box_height)
            plt.arrow(x_pos, arrow_start_y, 0, arrow_length,
                      head_width=0.02, head_length=0.015,
                      fc='black', ec='black', length_includes_head=True)
        y_pos -= spacing
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    plt.title("Overview of the CNN-LSTM Architecture",
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig("Figure2.png", dpi=1200, bbox_inches='tight')
    plt.show()
if __name__ == "__main__":
    draw_architecture()