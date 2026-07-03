import hashlib

class TensorIR:
    def __init__(self, token_ids, gc_context, metadata_label, sequence="", sw_score=0, nw_score=0):
        self.token_ids = token_ids
        self.gc_context = gc_context
        self.metadata_label = metadata_label
        self.sequence = sequence
        self.sw_score = sw_score
        self.nw_score = nw_score
        
    def __repr__(self):
        return f"TensorIR(Shape: [1, {len(self.token_ids)}], GC: {self.gc_context:.3f}, SW: {self.sw_score}, NW: {self.nw_score}, T_IDs: {self.token_ids}, Seq: {self.sequence})"

class IRGenerator:
    def __init__(self, bpe_vocab_merges):
        self.vocab = list(bpe_vocab_merges)
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        
    def _get_id(self, token_val):
        if token_val in self.token_to_id:
            return self.token_to_id[token_val]
        
        numeric_hash = int(hashlib.md5(token_val.encode()).hexdigest(), 16)
        return (numeric_hash % 100) + len(self.vocab)

    def generate(self, ast_node):
        ir_collection = []
        self._traverse_and_build(ast_node, ir_collection)
        return ir_collection
        
    def _traverse_and_build(self, node, ir_collection):
        if node.node_type == "CodingRegion_ORF" and node.value and "Context Validated" in node.value:
            try:
                gc_str = node.value.split("GC=")[1].split("%")[0]
                gc_context = float(gc_str) / 100.0
                
                sw_str = node.value.split("SW=")[1].split(" |")[0].replace("]", "")
                sw_score = int(sw_str)
                
                nw_str = node.value.split("NW=")[1].replace("]", "")
                nw_score = int(nw_str)
            except Exception:
                gc_context = 0.0
                sw_score = 0
                nw_score = 0
                
            token_ids = []
            tokens_raw = []
            for child in node.children:
                if child.node_type == "Token_BPE":
                    token_ids.append(self._get_id(child.value))
                    tokens_raw.append(child.value)
                    
            if len(token_ids) > 0:
                raw_seq = "".join(tokens_raw)
                tensor = TensorIR(token_ids, gc_context, metadata_label=node.node_type, sequence=raw_seq, sw_score=sw_score, nw_score=nw_score)
                ir_collection.append(tensor)
            
        for child in node.children:
            self._traverse_and_build(child, ir_collection)
