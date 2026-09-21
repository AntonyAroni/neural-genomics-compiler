import sys
import os
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compiler.utils.utils import read_fasta
from compiler.frontend.lexer import NeuralLexer
from compiler.frontend.parser import NeuralParser
from compiler.middle_end.semantic import SemanticAnalyzer
from compiler.middle_end.ir_generator import IRGenerator
from compiler.backend.optimizer import NeuralOptimizer
from compiler.backend.code_generator import CodeGenerator
from compiler.runtime.inference_engine import NeuralInferenceEngine

def main():
    dummy_fasta = os.path.join(os.path.dirname(__file__), "test.fasta")
    
    print("=== TEST COMPLETO: COMPILADOR + INFERENCIA CNN EN GPU (PyTorch) ===")
    
    # Detección del acelerador (NPU/GPU/CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Aceleración de Hardware detectada: {device}")
    
    lexer = NeuralLexer(mode='bpe', bpe_vocab_size=30)
    parser = NeuralParser()
    semantic = SemanticAnalyzer(min_length=5, max_n_ratio=0.4)
    optimizer = NeuralOptimizer(target_precision="INT8")
    
    for header, seq in read_fasta(dummy_fasta):
        print(f"\nProcesando FASTA: {header}")
        print("-" * 50)
        
        print("[1/6] Lexer BPE...")
        lexer.train(seq)
        tokens = lexer.tokenize(seq)                                  
        
        print("[2/6] Sintáctico (AST)...")
        ast = parser.parse(tokens)                                    
        
        print("[3/6] Semántico...")
        valid_ast = semantic.analyze(ast)                             
        
        print("[4/6] Código Intermedio (IR)...")
        vocab = list(lexer.bpe.merges.values())
        ir_gen = IRGenerator(bpe_vocab_merges=vocab)
        ir_tensors = ir_gen.generate(valid_ast)                       
        
        print("[5/6] Optimización (Cuantización)...")
        optimized_tensors = optimizer.optimize(ir_tensors)            
        
        print("[6/6] Código Objeto (Payload Tensor)...")
        code_gen = CodeGenerator(vocab_size=len(vocab))
        payloads = code_gen.generate(optimized_tensors)
        
        print(f"\n[*] COMPILACIÓN TERMINADA. Iniciando RUNTIME de la Red Neuronal ({device})...")
        
        # Instanciamos el motor de inferencia neuronal
        engine = NeuralInferenceEngine(vocab_size=len(vocab) + 105, device=device)
        
        for i, payload in enumerate(payloads):
            bpe_tokens = payload["features"]
            gc_context = payload["gc_context"]
            
            prob, is_compiled = engine.predict(bpe_tokens, gc_context)
            
            if is_compiled and i == 0:
                print("    [⚡] Optimización JIT: TorchDynamo + Triton Activado")
                
            if prob > 0.55:
                pred = "Gen Funcional / Región Altamente Activa"
            elif prob > 0.45:
                pred = "Región Estructural Estándar"
            else:
                pred = "Secuencia Basura / Pseudogén Inactivo"
            
            print(f" -> Bloque {i+1} [{payload['metadata']}]:")
            print(f"    Secuencia: {payload.get('sequence', '')}")
            print(f"    Métricas Biológicas: GC={payload['gc_context']:.1%} | Score SW (Local)={payload.get('sw_score', 0)} | Score NW (Global)={payload.get('nw_score', 0)}")
            print(f"    Probabilidad Activación = {prob:.4f} | Predicción = {pred}")
        
        print("-" * 50)

if __name__ == "__main__":
    main()
