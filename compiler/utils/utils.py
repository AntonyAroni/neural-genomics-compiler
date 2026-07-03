def read_fasta(file_path):
    """
    Lee un archivo FASTA y genera tuplas (header, sequence).
    Maneja secuencias multilinea de manera eficiente.
    """
    with open(file_path, 'r') as f:
        header = ""
        seq = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    yield header, "".join(seq)
                header = line[1:]
                seq = []
            else:
                seq.append(line)
        if header:
            yield header, "".join(seq)
