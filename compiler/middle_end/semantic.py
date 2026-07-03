from compiler.middle_end.bio_metrics import smith_waterman_optimized, needleman_wunsch_optimized

class SemanticAnalyzer:
    def __init__(self, min_length=3, max_n_ratio=0.3):
        self.min_length = min_length
        self.max_n_ratio = max_n_ratio
        
    def analyze(self, ast_node):
        valid_children = []
        for child in ast_node.children:
            validated_child = self.analyze(child)
            if validated_child:
                valid_children.append(validated_child)
                
        ast_node.children = valid_children
                
        if ast_node.node_type in ["CodingRegion_ORF", "NonCodingRegion"]:
            seq = self._extract_sequence(ast_node)
            
            if len(seq) < self.min_length:
                return None
                
            n_count = seq.count('N')
            if len(seq) > 0 and (n_count / len(seq)) > self.max_n_ratio:
                return None
                
            gc_content = self._calculate_gc(seq)
            
            reference_motif = "ATGCGTAC"
            sw_score = smith_waterman_optimized(seq, reference_motif)
            nw_score = needleman_wunsch_optimized(seq, reference_motif)
            
            if sw_score < 4:
                return None
            
            ast_node.value = f"Context Validated [L={len(seq)}bp | GC={gc_content:.1f}% | SW={sw_score} | NW={nw_score}]"
            
        return ast_node
        
    def _extract_sequence(self, node):
        seq = ""
        if node.node_type == "Token_BPE" and node.value:
            seq += node.value
        for child in node.children:
            seq += self._extract_sequence(child)
        return seq
        
    def _calculate_gc(self, sequence):
        if not sequence:
            return 0.0
        g = sequence.count('G')
        c = sequence.count('C')
        return (g + c) / len(sequence) * 100.0
