import re
from collections import Counter

class Token:
    def __init__(self, type_, value, position, metadata=None):
        self.type = type_
        self.value = value
        self.position = position
        self.metadata = metadata or {}
        
    def __repr__(self):
        return f"Token({self.type}, pos={self.position}, len={len(self.value)})"

class BPETokenizer:
    def __init__(self, vocab_size=50):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = set("ACGTN")

    def train(self, sequence):
        num_merges = self.vocab_size - len(self.vocab)
        word = " ".join(sequence.upper())
        
        for _ in range(num_merges):
            pairs = Counter()
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[(symbols[i], symbols[i+1])] += 1
            
            if not pairs:
                break
            
            best_pair = max(pairs, key=pairs.get)
            
            bigram = re.escape(' '.join(best_pair))
            p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
            merged_token = ''.join(best_pair)
            word = p.sub(merged_token, word)
            self.merges[best_pair] = merged_token

    def tokenize(self, sequence):
        sequence = sequence.upper()
        if not self.merges:
            return [Token("BPE_PATCH", c, i) for i, c in enumerate(sequence)]
        
        word = " ".join(sequence)
        for pair, merged in self.merges.items():
            bigram = re.escape(' '.join(pair))
            p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
            word = p.sub(merged, word)
            
        tokens = []
        pos = 0
        for token_str in word.split():
            tokens.append(Token("BPE_PATCH", token_str, pos))
            pos += len(token_str)
        return tokens

class NeuralLexer:
    def __init__(self, mode='bpe', k=6, bpe_vocab_size=30):
        self.mode = mode 
        self.k = k
        self.valid_chars = set("ACGTN")
        
        if mode == 'bpe':
            self.bpe = BPETokenizer(vocab_size=bpe_vocab_size)

    def train(self, sequence):
        if self.mode == 'bpe':
            self.bpe.train(sequence)

    def tokenize(self, sequence):
        sequence = sequence.upper()
        tokens = []
        
        if self.mode == 'fixed_kmer':
            for i in range(len(sequence) - self.k + 1):
                chunk = sequence[i:i+self.k]
                if all(c in self.valid_chars for c in chunk):
                    tokens.append(Token("KMER", chunk, i))
                else:
                    tokens.append(Token("UNKNOWN", chunk, i))
                    
        elif self.mode == 'bpe':
            tokens = self.bpe.tokenize(sequence)
                
        return tokens
