import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    
    print("=== TEST FASE 2: ANÁLISIS SINTÁCTICO (PARSER) ===")
    
    # Instanciamos Fase 1 y Fase 2
    lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
    parser = NeuralParser()
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nProcesando FASTA: {header}")
        
        # Flujo continuo: Lexer -> Parser
        lexer.train(seq)
        tokens = lexer.tokenize(seq)
        print(f"[*] Fase 1 completada: {len(tokens)} Parches BPE extraídos.")
        
        print("[*] Iniciando Fase 2: Construcción del AST...")
        ast = parser.parse(tokens)
        
        print("\nÁrbol de Sintaxis Abstracta (AST) Generado:")
        print(ast)

if __name__ == "__main__":
    main()
