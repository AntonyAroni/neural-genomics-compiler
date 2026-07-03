import time
import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from compiler.runtime.models.nucleic_transformer import HybridNucleicTransformer

def run_benchmarks():
    os.makedirs('benchmarks/results', exist_ok=True)
    
    print("Running Inference Benchmark on RTX 4050...")
    vocab_size = 200
    model = HybridNucleicTransformer(vocab_size=vocab_size, embed_dim=64, num_heads=4, hidden_dim=128)
    model.eval()
    
    # Simulate a batch of 32 sequences of length 1024
    input_ids = torch.randint(0, vocab_size, (32, 1024))
    context = torch.rand((32, 3))
    
    # Vanilla CPU
    start_time = time.perf_counter()
    with torch.no_grad():
        _ = model(input_ids, context)
    cpu_vanilla_ms = (time.perf_counter() - start_time) * 1000
    print(f"Vanilla CPU (FP32): {cpu_vanilla_ms:.2f} ms")
    
    # Quantized CPU (PTDQ)
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    start_time = time.perf_counter()
    with torch.no_grad():
        _ = quantized_model(input_ids, context)
    cpu_quantized_ms = (time.perf_counter() - start_time) * 1000
    print(f"Quantized CPU (INT8): {cpu_quantized_ms:.2f} ms")
    
    if torch.cuda.is_available():
        print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
        model_gpu = model.cuda()
        input_ids_gpu = input_ids.cuda()
        context_gpu = context.cuda()
        
        # Cold start (compilation)
        start_time = time.perf_counter()
        jit_model = torch.compile(model_gpu, mode="reduce-overhead")
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            with torch.no_grad():
                _ = jit_model(input_ids_gpu, context_gpu)
        torch.cuda.synchronize()
        gpu_cold_ms = (time.perf_counter() - start_time) * 1000
        print(f"GPU JIT Cold Start (FP16): {gpu_cold_ms:.2f} ms")
        
        # Warm start
        start_time = time.perf_counter()
        iters = 10
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            with torch.no_grad():
                for _ in range(iters):
                    _ = jit_model(input_ids_gpu, context_gpu)
        torch.cuda.synchronize()
        gpu_warm_ms = ((time.perf_counter() - start_time) * 1000) / iters
        print(f"GPU JIT Warm Start (FP16): {gpu_warm_ms:.2f} ms")
        
        # Generate plot
        labels = ['Vanilla CPU\n(FP32)', 'PTDQ CPU\n(INT8)', 'Triton JIT\nGPU (Cold)', 'Triton JIT\nGPU (Warm)']
        latency = [cpu_vanilla_ms, cpu_quantized_ms, gpu_cold_ms, gpu_warm_ms]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#e63946', '#457b9d', '#1d3557', '#2a9d8f']
        bars = ax.bar(labels, latency, color=colors, edgecolor='black', linewidth=1.5)

        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, yval * 1.15, f'{yval:.2f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')

        ax.set_ylabel('Inference Latency (ms) - Log Scale', fontsize=12, fontweight='bold')
        ax.set_title('Neural Engine Inference Latency by Hardware Backend', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.set_ylim(bottom=1, top=50000)

        plt.tight_layout()
        plt.savefig('benchmarks/results/inference_latency.png', dpi=300)
        print("Updated inference_latency.png saved.")
        
        # Save raw data to JSON for reproducibility
        import json
        metrics = {
            "hardware_detected": torch.cuda.get_device_name(0),
            "batch_size": 32,
            "sequence_length": 1024,
            "results_ms": {
                "vanilla_cpu_fp32": round(cpu_vanilla_ms, 2),
                "quantized_cpu_int8": round(cpu_quantized_ms, 2),
                "triton_gpu_cold_fp16": round(gpu_cold_ms, 2),
                "triton_gpu_warm_fp16": round(gpu_warm_ms, 2)
            },
            "speedups": {
                "ptdq_vs_cpu": f"{(cpu_vanilla_ms - cpu_quantized_ms) / cpu_vanilla_ms * 100:.2f}% reduction",
                "gpu_warm_vs_cpu": f"{(cpu_vanilla_ms - gpu_warm_ms) / cpu_vanilla_ms * 100:.2f}% reduction",
                "gpu_warm_speedup": f"{cpu_vanilla_ms / gpu_warm_ms:.2f}x faster"
            }
        }
        with open('benchmarks/results/empirical_latency_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        print("Raw empirical metrics saved to benchmarks/results/empirical_latency_metrics.json")
        
    else:
        print("No GPU detected for full benchmark.")

if __name__ == '__main__':
    run_benchmarks()
