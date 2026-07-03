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
from compiler.runtime.runtime_pytorch_cnn import PyTorchGenomicsCNN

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
        
        # Instanciamos el modelo PyTorch nativo y lo transferimos a la memoria de la GPU
        cnn_model = PyTorchGenomicsCNN(vocab_size=len(vocab)).to(device)
        
        # ---------------------------------------------------------
        # OPTIMIZACIÓN DE VANGUARDIA: PyTorch 2.0+ (TorchDynamo)
        # ---------------------------------------------------------
        try:
            cnn_model = torch.compile(cnn_model, mode="reduce-overhead")
            print("    [⚡] Optimización JIT: TorchDynamo + Triton Activado")
        except Exception:
            pass
            
        cnn_model.eval() # Fijamos el modelo en modo inferencia pura
        
        with torch.no_grad():
            for i, payload in enumerate(payloads):
                input_ids = torch.tensor(payload["features"], dtype=torch.long).unsqueeze(0).to(device)
                gc_context = torch.tensor([[payload["gc_context"]]], dtype=torch.float32).to(device)
                
                # ---------------------------------------------------------
                # OPTIMIZACIÓN AMP (Automatic Mixed Precision)
                # ---------------------------------------------------------
                device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
                dtype_amp = torch.float16 if device_type == 'cuda' else torch.bfloat16
                
                with torch.autocast(device_type=device_type, dtype=dtype_amp):
                    # Paso Forward sobre la CNN en Hardware Acelerado FP16
                    prob = cnn_model(input_ids, gc_context).item()
                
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
