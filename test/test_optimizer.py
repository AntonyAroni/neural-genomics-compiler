import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser
from compiler.middle_end.semantic import SemanticAnalyzer
from compiler.middle_end.ir_generator import IRGenerator
from compiler.backend.optimizer import NeuralOptimizer

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    
    print("=== TEST FASE 5: OPTIMIZACIÓN DE CÓDIGO ===")
    
    lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
    parser = NeuralParser()
    semantic = SemanticAnalyzer(min_length=5, max_n_ratio=0.4)
    optimizer = NeuralOptimizer(target_precision="INT8")
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nProcesando FASTA: {header}")
        
        # [Pipeline Fases 1 a 4]
        lexer.train(seq)
        tokens = lexer.tokenize(seq)
        ast = parser.parse(tokens)
        valid_ast = semantic.analyze(ast)
        
        bpe_vocab_merges = list(lexer.bpe.merges.values())
        ir_gen = IRGenerator(bpe_vocab_merges=bpe_vocab_merges)
        ir_tensors = ir_gen.generate(valid_ast)
        
        print("\n[*] Representación IR en Alta Precisión (Pesada - Fase 4):")
        for t in ir_tensors:
            print(f" -> {t}")
            
        # [Fase 5: Optimización Neuronal]
        print("\n[*] Aplicando Optimizaciones: Cuantización (Compresión de FP32 a INT8)...")
        optimized_tensors = optimizer.optimize(ir_tensors)
        
        print("\n[*] Tensores Finales Optimizados (Ligeros - Listos para Edge AI):")
        for opt in optimized_tensors:
            print(f" -> {opt}")

if __name__ == "__main__":
    main()
