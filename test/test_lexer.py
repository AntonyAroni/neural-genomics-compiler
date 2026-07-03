import sys
import os

# Permitir la importación del compilador desde la subcarpeta test
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    # with open(dummy_fasta, "w") as f:
    #     f.write(">Secuencia_Prueba_1\n")
    #     f.write("ATGCGTAACGTACGTAGCTAGCTAGCTGATGCTAGCTGATCGATCGTAGCTGATCGTACGTAGNNNATG\n")
        
    print("=== TEST FASE 1: ANÁLISIS LÉXICO (CON BPE) ===")
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nLeyendo FASTA: {header} (Longitud: {len(seq)} bp)")
        
        # Prueba 1: Lexer Clásico (K-mers fijos estilo Seq)
        print("\n--- 1. Tokenizador Clásico (K-mers de tamaño 4, superpuestos) ---")
        fixed_lexer = NeuralLexer(mode='fixed_kmer', k=4)
        fixed_tokens = fixed_lexer.tokenize(seq)
        print(f"Total de tokens extraídos: {len(fixed_tokens)}")
        print("Muestra (primeros 5):", fixed_tokens[:5])
        
        # Prueba 2: Lexer BPE (Estado del Arte)
        print("\n--- 2. Neural Tokenizer (Byte-Pair Encoding BPE, estado del arte) ---")
        # Entrenaremos un pequeño vocabulario BPE (vocab_size=30)
        bpe_lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
        print("Entrenando vocabulario BPE con la secuencia actual...")
        bpe_lexer.train(seq)
        
        print("Fusión de tokens aprendidos (Motivos descubiertos):", bpe_lexer.bpe.merges)
        
        bpe_tokens = bpe_lexer.tokenize(seq)
        print(f"\nTotal de tokens extraídos (Comprimido de {len(seq)} a {len(bpe_tokens)}): {len(bpe_tokens)}")
        print("Muestra de Parches BPE extraídos (primeros 10):")
        for t in bpe_tokens[:10]:
            print(f"  {t} -> Subpalabra: {t.value}")

if __name__ == "__main__":
    main()
