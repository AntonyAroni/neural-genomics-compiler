import numpy as np

class OptimizedTensor:
    def __init__(self, tensor_ir, precision="INT8"):
        self.original_ids = np.array(tensor_ir.token_ids, dtype=np.int32)
        self.gc_context = tensor_ir.gc_context
        self.metadata_label = tensor_ir.metadata_label
        self.precision = precision
        self.sequence = getattr(tensor_ir, "sequence", "")
        self.sw_score = getattr(tensor_ir, "sw_score", 0)
        self.nw_score = getattr(tensor_ir, "nw_score", 0)
        self.quantized_gc = int(self.gc_context * 127)
        self.size_bytes = self.original_ids.nbytes + 1

    def __repr__(self):
        return f"OptimizedTensor({self.precision}, GC:{self.quantized_gc}, Size:{self.size_bytes}B)"

class NeuralOptimizer:
    def __init__(self, target_precision="INT8"):
        self.target_precision = target_precision

    def optimize(self, ir_tensors):
        return [OptimizedTensor(t, precision=self.target_precision) for t in ir_tensors]
