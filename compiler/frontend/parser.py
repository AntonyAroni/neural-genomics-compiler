class ASTNode:
    def __init__(self, node_type, children=None, value=None):
        self.node_type = node_type
        self.children = children if children is not None else []
        self.value = value
        
    def __repr__(self, level=0):
        indent = "  " * level
        node_desc = f"{indent}└─ [{self.node_type}]"
        if self.value:
            node_desc += f": {self.value}"
        
        ret = node_desc + "\n"
        for child in self.children:
            ret += child.__repr__(level + 1)
        return ret

class NeuralParser:
    def __init__(self):
        self.start_codons = ["ATG"]
        self.stop_codons = ["TAA", "TAG", "TGA"]

    def parse(self, tokens):
        root = ASTNode("GenomicSequence")
        
        current_region = ASTNode("NonCodingRegion")
        in_coding_region = False
        
        for token in tokens:
            val = token.value
            
            contains_start = any(codon in val for codon in self.start_codons)
            contains_stop = any(codon in val for codon in self.stop_codons)
            
            if contains_start and not in_coding_region:
                if current_region.children:
                    root.children.append(current_region)
                
                in_coding_region = True
                current_region = ASTNode("CodingRegion_ORF")
                current_region.children.append(ASTNode("Token_BPE", value=val))
                
                if contains_stop:
                    root.children.append(current_region)
                    in_coding_region = False
                    current_region = ASTNode("NonCodingRegion")
                    
            elif contains_stop and in_coding_region:
                current_region.children.append(ASTNode("Token_BPE", value=val))
                root.children.append(current_region)
                
                in_coding_region = False
                current_region = ASTNode("NonCodingRegion")
                
            else:
                current_region.children.append(ASTNode("Token_BPE", value=val))
                
        if current_region.children:
            root.children.append(current_region)
            
        return root
