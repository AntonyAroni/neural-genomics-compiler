class ASTNode:
    pass

class SequenceDeclNode(ASTNode):
    def __init__(self, name, sequence):
        self.name = name
        self.sequence = sequence

class CompareNode(ASTNode):
    def __init__(self, seq_name1, seq_name2, method):
        self.seq_name1 = seq_name1
        self.seq_name2 = seq_name2
        self.method = method

class PredictNode(ASTNode):
    def __init__(self, seq_name):
        self.seq_name = seq_name

class LoadFastaNode(ASTNode):
    def __init__(self, filename, seq_name):
        self.filename = filename
        self.seq_name = seq_name

class ScheduleNode(ASTNode):
    def __init__(self, target):
        self.target = target

class DSLParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def current_token(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def consume(self, expected_kind, expected_value=None):
        kind, value = self.current_token()
        if kind == expected_kind and (expected_value is None or value == expected_value):
            self.pos += 1
            return value
        raise SyntaxError(f"Sintaxis inválida. Se esperaba {expected_kind} '{expected_value}', pero se encontró {kind} '{value}'")

    def parse(self):
        statements = []
        while self.pos < len(self.tokens):
            kind, value = self.current_token()
            
            if value == "SEQUENCE":
                statements.append(self.parse_sequence_decl())
            elif value == "LOAD":
                statements.append(self.parse_load_fasta())
            elif value == "COMPARE":
                statements.append(self.parse_compare())
            elif value == "PREDICT":
                statements.append(self.parse_predict())
            elif value == "SCHEDULE":
                statements.append(self.parse_schedule())
            else:
                raise SyntaxError(f"Instrucción desconocida: {value}")
                
        return statements

    def parse_sequence_decl(self):
        self.consume('KEYWORD', 'SEQUENCE')
        name = self.consume('ID')
        self.consume('ASSIGN')
        sequence = self.consume('STRING')
        return SequenceDeclNode(name, sequence)

    def parse_compare(self):
        self.consume('KEYWORD', 'COMPARE')
        name1 = self.consume('ID')
        self.consume('KEYWORD', 'AND')
        name2 = self.consume('ID')
        self.consume('KEYWORD', 'USING')
        
        kind, method = self.current_token()
        if method in ['LOCAL_ALIGNMENT', 'GLOBAL_ALIGNMENT']:
            self.consume('KEYWORD')
            return CompareNode(name1, name2, method)
        else:
            raise SyntaxError("El método debe ser LOCAL_ALIGNMENT o GLOBAL_ALIGNMENT")

    def parse_predict(self):
        self.consume('KEYWORD', 'PREDICT')
        self.consume('KEYWORD', 'FUNCTION')
        self.consume('KEYWORD', 'FOR')
        name = self.consume('ID')
        return PredictNode(name)
        
    def parse_load_fasta(self):
        self.consume('KEYWORD', 'LOAD')
        self.consume('KEYWORD', 'FASTA')
        filename = self.consume('STRING')
        self.consume('KEYWORD', 'INTO')
        seq_name = self.consume('ID')
        return LoadFastaNode(filename, seq_name)

    def parse_schedule(self):
        self.consume('KEYWORD', 'SCHEDULE')
        self.consume('KEYWORD', 'ON')
        kind, value = self.current_token()
        if value in ['GPU', 'CPU']:
            self.consume('KEYWORD')
            return ScheduleNode(value)
        else:
            raise SyntaxError("El target de schedule debe ser GPU o CPU")
