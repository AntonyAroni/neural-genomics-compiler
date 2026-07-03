import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser
from compiler.middle_end.semantic import SemanticAnalyzer

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    
    print("=== TEST FASE 3: ANÁLISIS SEMÁNTICO ===")
    
    # Inicialización de las 3 Fases del Compilador
    lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
    parser = NeuralParser()
    # Semántica: Rechazar secuencias muy cortas (< 5) o con más de 40% de "N"s
    semantic = SemanticAnalyzer(min_length=5, max_n_ratio=0.4)
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nProcesando FASTA: {header}")
        
        # [Fase 1]
        lexer.train(seq)
        tokens = lexer.tokenize(seq)
        
        # [Fase 2]
        ast = parser.parse(tokens)
        print("\n[*] Árbol Sintáctico (AST) en crudo (Resultados Fase 2):")
        print(ast)
        
        # [Fase 3]
        print("\n[*] Validando Semántica y Podando Árbol (Fase 3)...")
        valid_ast = semantic.analyze(ast)
        
        print("\n[*] Árbol Semántico Validado Final:")
        print(valid_ast)

if __name__ == "__main__":
    main()
