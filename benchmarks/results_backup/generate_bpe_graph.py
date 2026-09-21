import matplotlib.pyplot as plt

categories = ['3-mers (Baseline)', 'BPE (Ours)']
tokens = [50000, 14844]

plt.figure(figsize=(6, 5))
bars = plt.bar(categories, tokens, color=['#d62728', '#2ca02c'], alpha=0.8)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 500, f'{yval:,}', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.title('BPE Lexer Token Array Compression', fontsize=14, fontweight='bold')
plt.ylabel('Sequence Length (Tokens)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('/home/antony/Documents/PAPER_COMP/benchmarks/results/bpe_compression.png', dpi=300)
print("BPE Graph regenerated successfully.")
