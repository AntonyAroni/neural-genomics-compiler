import re

class DSLLexer:
    def __init__(self):
        self.rules = [
            ('COMMENT', r'//.*'),
            ('STRING', r'"[^"]+"'),
            ('KEYWORD', r'\b(SEQUENCE|COMPARE|AND|USING|LOCAL_ALIGNMENT|GLOBAL_ALIGNMENT|PREDICT|FUNCTION|FOR|LOAD|FASTA|INTO|SCHEDULE|ON|GPU|CPU)\b'),
            ('NUMBER', r'\b\d+\b'),
            ('ID', r'[a-zA-Z_][a-zA-Z0-9_]*'),
            ('ASSIGN', r'='),
            ('WHITESPACE', r'[ \t\n]+')
        ]
        self.regex = re.compile('|'.join(f'(?P<{name}>{pattern})' for name, pattern in self.rules))
        
    def tokenize(self, code):
        tokens = []
        for match in self.regex.finditer(code):
            kind = match.lastgroup
            value = match.group(kind)
            
            if kind == 'WHITESPACE' or kind == 'COMMENT':
                continue
            elif kind == 'STRING':
                value = value.strip('"')
                
            tokens.append((kind, value))
        return tokens
