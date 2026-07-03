# Neural Genomics Compiler (CompSeq)

A high-performance domain-specific compiler and execution engine for genomics sequences, blending classical sequence alignment algorithms with deep-learning-driven sequence function predictions. The system features a custom DSL, a multi-stage compiler pipeline (Frontend, Middle-end, Backend), and an optimized PyTorch/Triton runtime.

## 🚀 Key Features

* **Custom Genomics DSL (`.compseq`)**: Express genome processing pipelines using an intuitive domain-specific language.
* **Classical Sequence Alignment**: Optimized Python implementations of Smith-Waterman (local alignment) and Needleman-Wunsch (global alignment) algorithms.
* **Neural Sequence Analysis**:
  * **Dynamic BPE Tokenization**: Automatically trains Byte-Pair Encoding vocabularies on input genetic sequences.
  * **Semantic Validation**: Built-in static analysis to verify genomics DSL AST structures.
  * **IR Generation**: Compiles tokenized representations into custom intermediate representation (IR) tensors.
  * **Neural Optimization**: Hardware-aware optimizations, including target precision options (e.g., `INT8` quantization).
* **High-Performance JIT Runtime**:
  * Seamless CPU/GPU scheduling.
  * Integration with PyTorch JIT (`torch.compile` / TorchDynamo) and Triton backend for accelerated neural inference.
* **Benchmark & Verification Suite**: Thorough performance profiling utilities and components tests.

---

## 📁 Repository Structure

```
neural-genomics-compiler/
├── compiler/                  # Core Compiler Source Code
│   ├── frontend/              # Lexers & Parsers for DSL and BPE
│   ├── middle_end/            # Classical Bio-algorithms & Semantic Validation
│   ├── backend/               # Optimizers & Payload Generators
│   ├── runtime/               # PyTorch/Triton Inference Engine
│   └── utils/                 # File readers and core helper utilities
├── benchmarks/                # Performance evaluation and plotting scripts
├── test/                      # Unit test suite for compiler stages
├── compseq_compiler.py        # Compiler Entry Point (CLI)
├── experimento.compseq        # Sample DSL Program
└── test.fasta                 # Sample FASTA genomic file
```

---

## 🛠️ Installation

### Prerequisites

* Python 3.8+
* PyTorch (with CUDA support if utilizing GPU acceleration)

### Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/neural-genomics-compiler.git
   cd neural-genomics-compiler
   ```

2. **Set up Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure PyTorch is installed according to your hardware configuration from [pytorch.org](https://pytorch.org/).)*

---

## ✍️ Writing CompSeq Programs

You can write programs in the `.compseq` language to load, align, and analyze DNA sequences.

### Example Program (`experimento.compseq`)
```txt
SEQUENCE objetivo = "ATGCGTAC"

LOAD FASTA "test.fasta" INTO genoma

COMPARE genoma_1 AND genoma_2 USING GLOBAL_ALIGNMENT
COMPARE genoma_2 AND genoma_3 USING LOCAL_ALIGNMENT

PREDICT FUNCTION FOR genoma_1

SCHEDULE ON CPU
PREDICT FUNCTION FOR genoma_2
```

---

## 🏃 Running the Compiler

To compile and run your `.compseq` program, execute the following command:

```bash
python compseq_compiler.py experimento.compseq
```

### Expected Output Structure
```
[*] Starting CompSeq Engine (Backend: cuda)
--------------------------------------------------
[>] Sequence loaded from 'test.fasta': 'genoma_1' [Header 1] (120 bp)
[>] Sequence loaded from 'test.fasta': 'genoma_2' [Header 2] (180 bp)
...
[>] Evaluating: GLOBAL_ALIGNMENT between 'genoma_1' and 'genoma_2'
    -> Global Score (Needleman-Wunsch) = 85.0
...
[>] Compiling neural pipeline for 'genoma_1'...
       [⚡] JIT Optimization: TorchDynamo + Triton Active
    -> Internal Block 1:
       GC=48.2% | SW=120
       Prediction = Functional Gene / Highly Active Region (Prob: 0.8942)
```

---

## 🔬 Testing and Benchmarks

### Running Tests
To verify all stages of the compiler, run the unit test suite:
```bash
python -m unittest discover -s test
```

### Running Benchmarks
To evaluate compiler latency and alignment throughput, run the benchmark suite:
```bash
python benchmarks/benchmark_suite.py
```
