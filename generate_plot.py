import matplotlib.pyplot as plt
import numpy as np

labels = ['Vanilla CPU\n(FP32)', 'PTDQ CPU (Ours)\n(INT8)']
latency = [715.24, 666.14]

fig, ax = plt.subplots(figsize=(7, 5))

colors = ['#e63946', '#457b9d']
bars = ax.bar(labels, latency, color=colors, edgecolor='black', linewidth=1.5, width=0.5)

# Add text labels on top of bars
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 5, f'{yval:.2f} ms', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Inference Latency (ms)', fontsize=12, fontweight='bold')
ax.set_title('Neural Engine Inference Latency: FP32 vs INT8', fontsize=14, fontweight='bold')
ax.set_ylim(bottom=0, top=800)

plt.tight_layout()
plt.savefig('/home/antony/Documents/PAPER_COMP/benchmarks/results/inference_latency.png', dpi=300)
