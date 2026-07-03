import time
import os
import torch
import torch.nn as nn
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from compiler.frontend.lexer import BPETokenizer
from compiler.middle_end.bio_metrics import smith_waterman_optimized
from compiler.runtime.models.nucleic_transformer import HybridNucleicTransformer

# Pure CNN Baseline
class PureCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + 3, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x, context):
        x = self.embedding(x).transpose(1, 2)
        x = torch.relu(self.conv(x))
        x = self.pool(x).squeeze(-1)
        z = torch.cat([x, context], dim=1)
        return self.classifier(z)

# Pure Transformer Baseline
class PureTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + 3, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x, context):
        x = self.embedding(x)
        attn_out, _ = self.attn(x, x, x)
        x = x + attn_out
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        z = torch.cat([x, context], dim=1)
        return self.classifier(z)


def read_fasta(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    return ''.join([line.strip() for line in lines[1:]])

def extract_orfs(sequence, num_samples=100):
    """Finds real ORFs (ATG ... STOP) and Random non-ORFs"""
    stops = ['TAA', 'TAG', 'TGA']
    orfs = []
    non_orfs = []
    
    # Very crude ORF finder for benchmark purposes
    for i in range(0, len(sequence)-1000, 3):
        if sequence[i:i+3] == 'ATG':
            for j in range(i+3, min(i+1500, len(sequence)), 3):
                if sequence[j:j+3] in stops:
                    if j - i > 300: # at least 100 codons
                        orfs.append(sequence[i:j+3])
                    break
        if len(orfs) >= num_samples // 2:
            break
            
    # Random non-ORFs
    for i in range(10000, len(sequence)-1000, 1000):
        if sequence[i:i+3] != 'ATG':
            non_orfs.append(sequence[i:i+500])
        if len(non_orfs) >= num_samples // 2:
            break
            
    return orfs, non_orfs

def run_benchmarks():
    os.makedirs('benchmarks/results', exist_ok=True)
    print("Loading E. coli genome...")
    ecoli = read_fasta('data/ecoli.fasta')
    seq_subset = ecoli[:50000]
    
    tokenizer = BPETokenizer(vocab_size=200)
    tokenizer.train(seq_subset)
    
    print("\n--- Neural Inference & Memory Benchmark (5 runs) ---")
    vocab_size = 200
    model = HybridNucleicTransformer(vocab_size=vocab_size, embed_dim=64, num_heads=4, hidden_dim=128)
    model.eval()
    
    input_ids = torch.randint(0, vocab_size, (32, 1024))
    context = torch.rand((32, 3))
    
    cpu_fp32_times = []
    cpu_int8_times = []
    gpu_fp16_times = []
    
    # 5 runs for CPU FP32
    for _ in range(5):
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids, context)
        cpu_fp32_times.append((time.perf_counter() - start_time) * 1000)
        
    # 5 runs for CPU INT8
    quantized_model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    for _ in range(5):
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = quantized_model(input_ids, context)
        cpu_int8_times.append((time.perf_counter() - start_time) * 1000)
        
    # GPU FP16
    peak_gpu_fp16 = 0
    if torch.cuda.is_available():
        model_gpu = model.cuda()
        input_ids_gpu = input_ids.cuda()
        context_gpu = context.cuda()
        jit_model = torch.compile(model_gpu, mode="reduce-overhead")
        
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            with torch.no_grad():
                _ = jit_model(input_ids_gpu, context_gpu) # warmup (cold start)
                torch.cuda.synchronize()
                
                for _ in range(5):
                    torch.cuda.reset_peak_memory_stats()
                    start_time = time.perf_counter()
                    for _ in range(10): # 10 batches per run to get sustained
                        _ = jit_model(input_ids_gpu, context_gpu)
                    torch.cuda.synchronize()
                    gpu_fp16_times.append(((time.perf_counter() - start_time) * 1000)/10.0)
                    if torch.cuda.max_memory_allocated() > peak_gpu_fp16:
                        peak_gpu_fp16 = torch.cuda.max_memory_allocated()
                        
    fp32_mean, fp32_std = np.mean(cpu_fp32_times), np.std(cpu_fp32_times)
    int8_mean, int8_std = np.mean(cpu_int8_times), np.std(cpu_int8_times)
    fp16_mean, fp16_std = np.mean(gpu_fp16_times), np.std(gpu_fp16_times)
    
    print(f"FP32 CPU Latency: {fp32_mean:.2f} +- {fp32_std:.2f} ms")
    print(f"INT8 CPU Latency: {int8_mean:.2f} +- {int8_std:.2f} ms")
    print(f"FP16 GPU Latency: {fp16_mean:.2f} +- {fp16_std:.2f} ms")
    
    print("\n--- Predictive Accuracy Benchmark (Architectural Ablation) ---")
    print("Extracting true ORFs from E. coli...")
    orfs, non_orfs = extract_orfs(ecoli, num_samples=4000)
    
    # Create stable token to ID mapping
    token_to_id = {}
    def get_token_id(t_val):
        if t_val not in token_to_id:
            token_to_id[t_val] = len(token_to_id) % vocab_size
        return token_to_id[t_val]

    X_data, y_data = [], []
    for seq in orfs:
        toks = [get_token_id(t.value) for t in tokenizer.tokenize(seq)]
        X_data.append(toks[:1024] + [0]*max(0, 1024-len(toks)))
        y_data.append(1)
    for seq in non_orfs:
        toks = [get_token_id(t.value) for t in tokenizer.tokenize(seq)]
        X_data.append(toks[:1024] + [0]*max(0, 1024-len(toks)))
        y_data.append(0)
        
    X_tensor = torch.tensor(X_data, dtype=torch.long)
    ctx_tensor = torch.rand((len(y_data), 3))
    y_tensor = torch.tensor(y_data, dtype=torch.float32)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, ctx_train, ctx_test, y_train, y_test = train_test_split(
        X_tensor, ctx_tensor, y_tensor, test_size=0.2, random_state=42
    )
    
    from torch.utils.data import TensorDataset, DataLoader
    train_dataset = TensorDataset(X_train, ctx_train, y_train)
    test_dataset = TensorDataset(X_test, ctx_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    models = {
        "Pure CNN": PureCNN(vocab_size, 64),
        "Pure Transformer": PureTransformer(vocab_size, 64, 4),
        "Hybrid Transformer": HybridNucleicTransformer(vocab_size, 64, 4, 128)
    }
    
    torch.manual_seed(42)
    results_f1 = {}
    for name, m in models.items():
        m = m.to(device)
        m.train()
        optimizer = torch.optim.Adam(m.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        for epoch in range(15):
            for batch_x, batch_ctx, batch_y in train_loader:
                batch_x, batch_ctx, batch_y = batch_x.to(device), batch_ctx.to(device), batch_y.to(device)
                optimizer.zero_grad()
                preds = m(batch_x, batch_ctx).squeeze()
                if preds.dim() == 0: preds = preds.unsqueeze(0)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()
            
        m.eval()
        all_preds = []
        all_true = []
        with torch.no_grad():
            for batch_x, batch_ctx, batch_y in test_loader:
                batch_x, batch_ctx = batch_x.to(device), batch_ctx.to(device)
                preds = (m(batch_x, batch_ctx).squeeze().cpu().numpy() > 0.5).astype(int)
                if preds.ndim == 0: preds = [preds.item()]
                all_preds.extend(preds)
                all_true.extend(batch_y.cpu().numpy())
        f1 = f1_score(all_true, all_preds, zero_division=0)
        results_f1[name] = float(f1)
        print(f"{name} F1-Score (Test Set): {f1:.4f}")
        
    results = {
        "latency_stats": {
            "fp32_mean": float(fp32_mean), "fp32_std": float(fp32_std),
            "int8_mean": float(int8_mean), "int8_std": float(int8_std),
            "fp16_mean": float(fp16_mean), "fp16_std": float(fp16_std)
        },
        "ablation_f1": results_f1
    }
    with open('benchmarks/results/final_polish_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
        
if __name__ == '__main__':
    run_benchmarks()
