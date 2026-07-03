import numpy as np

class CodeGenerator:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        
    def generate(self, optimized_tensors):
        payloads = []
        for tensor in optimized_tensors:
            features = np.array(tensor.original_ids, dtype=np.int32)
            
            gc_normalized = tensor.quantized_gc / 127.0
            
            payloads.append({
                "features": features,
                "gc_context": gc_normalized,
                "sw_score": getattr(tensor, "sw_score", 0),
                "nw_score": getattr(tensor, "nw_score", 0),
                "metadata": tensor.metadata_label,
                "sequence": getattr(tensor, "sequence", "")
            })
            
        return payloads
