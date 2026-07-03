import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser
from compiler.middle_end.semantic import SemanticAnalyzer
from compiler.middle_end.ir_generator import IRGenerator

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    
    print("=== TEST FASE 4: GENERACIÓN DE CÓDIGO INTERMEDIO (IR) ===")
    
    lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
    parser = NeuralParser()
    semantic = SemanticAnalyzer(min_length=5, max_n_ratio=0.4)
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nProcesando FASTA: {header}")
        
        # [Fases 1, 2, 3: Pipeline Acumulativo]
        lexer.train(seq)
        tokens = lexer.tokenize(seq)
        ast = parser.parse(tokens)
        valid_ast = semantic.analyze(ast)
        
        # [Fase 4: Interfaz de Matemáticas y Deep Learning]
        # El Generador de IR necesita el vocabulario fusionado por el Lexer BPE 
        # para emular los 'Embeddings' de Deep Learning
        bpe_vocab_merges = list(lexer.bpe.merges.values())
        ir_gen = IRGenerator(bpe_vocab_merges=bpe_vocab_merges)
        
        print("\n[*] Traducción del Árbol Validado a Tensores Numéricos (IR)...")
        ir_tensors = ir_gen.generate(valid_ast)
        
        print("\n[*] Representaciones Matemáticas (Tensores) Finales Listos para PyTorch/GPU:")
        for t in ir_tensors:
            print(f" -> {t}")

if __name__ == "__main__":
    main()
