import sys
import torch
from compiler.frontend.dsl_lexer import DSLLexer
from compiler.frontend.dsl_parser import DSLParser, SequenceDeclNode, CompareNode, PredictNode, LoadFastaNode, ScheduleNode
from compiler.middle_end.bio_metrics import smith_waterman_optimized, needleman_wunsch_optimized
from compiler.utils.utils import read_fasta

from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser
from compiler.middle_end.semantic import SemanticAnalyzer
from compiler.middle_end.ir_generator import IRGenerator
from compiler.backend.optimizer import NeuralOptimizer
from compiler.backend.code_generator import CodeGenerator
from compiler.runtime.inference_engine import NeuralInferenceEngine

class DSLEngine:
    def __init__(self):
        self.symbol_table = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.bpe_lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
        self.bio_parser = NeuralParser()
        self.semantic = SemanticAnalyzer()
        self.optimizer = NeuralOptimizer(target_precision="INT8")

    def execute(self, statements):
        print(f"[*] Starting CompSeq Engine (Backend: {self.device})")
        print("-" * 50)
        
        for stmt in statements:
            if isinstance(stmt, SequenceDeclNode):
                self.symbol_table[stmt.name] = stmt.sequence
                print(f"[>] Sequence loaded: '{stmt.name}' ({len(stmt.sequence)} bp)")
                
            elif isinstance(stmt, ScheduleNode):
                if stmt.target == 'GPU' and torch.cuda.is_available():
                    self.device = torch.device('cuda')
                    print(f"[!] Schedule altered: Forcing execution on GPU (CUDA)")
                elif stmt.target == 'CPU':
                    self.device = torch.device('cpu')
                    print(f"[!] Schedule altered: Forcing execution on pure CPU")
                else:
                    print(f"[!] Warning: {stmt.target} requested but unavailable. Falling back to {self.device}")
                    
            elif isinstance(stmt, LoadFastaNode):
                try:
                    idx = 1
                    for header, seq in read_fasta(stmt.filename):
                        var_name = f"{stmt.seq_name}_{idx}"
                        self.symbol_table[var_name] = seq
                        print(f"[>] Sequence loaded from '{stmt.filename}': '{var_name}' [{header}] ({len(seq)} bp)")
                        idx += 1
                except Exception as e:
                    print(f"[!] Error loading FASTA '{stmt.filename}': {e}")
                    
            elif isinstance(stmt, CompareNode):
                seq1 = self.symbol_table.get(stmt.seq_name1)
                seq2 = self.symbol_table.get(stmt.seq_name2)
                
                if not seq1 or not seq2:
                    print(f"[!] Error: Variables '{stmt.seq_name1}' or '{stmt.seq_name2}' undefined.")
                    continue
                    
                print(f"[>] Evaluating: {stmt.method} between '{stmt.seq_name1}' and '{stmt.seq_name2}'")
                
                if stmt.method == "LOCAL_ALIGNMENT":
                    score = smith_waterman_optimized(seq1, seq2)
                    print(f"    -> Local Score (Smith-Waterman) = {score}")
                elif stmt.method == "GLOBAL_ALIGNMENT":
                    score = needleman_wunsch_optimized(seq1, seq2)
                    print(f"    -> Global Score (Needleman-Wunsch) = {score}")
                    
            elif isinstance(stmt, PredictNode):
                seq = self.symbol_table.get(stmt.seq_name)
                if not seq:
                    print(f"[!] Error: Sequence '{stmt.seq_name}' undefined.")
                    continue
                    
                print(f"\n[>] Compiling neural pipeline for '{stmt.seq_name}'...")
                self._run_neural_backend(seq)

    def _run_neural_backend(self, seq):
        self.bpe_lexer.train(seq)
        tokens = self.bpe_lexer.tokenize(seq)
        
        ast = self.bio_parser.parse(tokens)
        valid_ast = self.semantic.analyze(ast)
        
        vocab = list(self.bpe_lexer.bpe.merges.values())
        ir_gen = IRGenerator(bpe_vocab_merges=vocab)
        ir_tensors = ir_gen.generate(valid_ast)
        
        optimized_tensors = self.optimizer.optimize(ir_tensors)
        
        code_gen = CodeGenerator(vocab_size=len(vocab))
        payloads = code_gen.generate(optimized_tensors)
        
        engine = NeuralInferenceEngine(vocab_size=len(vocab) + 105, device=self.device)
        
        for i, payload in enumerate(payloads):
            bpe_tokens = payload["features"]
            gc_context = payload["gc_context"]
            
            prob, is_compiled = engine.predict(bpe_tokens, gc_context)
            
            if is_compiled and i == 0:
                print("       [⚡] JIT Optimization: TorchDynamo + Triton Active")
                    
            if prob > 0.55:
                pred = "Functional Gene / Highly Active Region"
            elif prob > 0.45:
                pred = "Standard Structural Region"
            else:
                pred = "Junk Sequence / Inactive Pseudogene"
                
            print(f"    -> Internal Block {i+1}:")
            print(f"       GC={payload['gc_context']:.1%} | SW={payload.get('sw_score', 0)}")
            print(f"       Prediction = {pred} (Prob: {prob:.4f})")

def main():
    if len(sys.argv) < 2:
        print("Usage: python compseq_compiler.py <file.compseq>")
        sys.exit(1)
        
    filename = sys.argv[1]
    with open(filename, 'r') as f:
        code = f.read()
        
    lexer = DSLLexer()
    tokens = lexer.tokenize(code)
    
    parser = DSLParser(tokens)
    statements = parser.parse()
    
    engine = DSLEngine()
    engine.execute(statements)

if __name__ == "__main__":
    main()
