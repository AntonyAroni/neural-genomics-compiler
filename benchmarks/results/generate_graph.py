import matplotlib.pyplot as plt

categories = ['CPU (FP32)', 'CPU PTDQ (INT8)', 'GPU Warm (FP16)']
latencies = [387.84, 367.58, 1.70]
errors = [33.87, 13.30, 0.20]

plt.figure(figsize=(8, 5))
bars = plt.bar(categories, latencies, yerr=errors, capsize=10, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 10, f'{yval} ms', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.title('Hybrid Transformer Sustained Inference Latency', fontsize=14, fontweight='bold')
plt.ylabel('Latency (ms) - Log Scale', fontsize=12)
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('/home/antony/Documents/PAPER_COMP/benchmarks/results/inference_latency.png', dpi=300)
print("Graph regenerated successfully.")
