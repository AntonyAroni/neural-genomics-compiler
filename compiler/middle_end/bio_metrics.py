import torch

def to_numeric(seq, device):
    return torch.tensor([ord(c) for c in seq], dtype=torch.int8, device=device)

def smith_waterman_optimized(seq1, seq2, match_score=2, mismatch_score=-1, gap_penalty=-2):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0: return 0

    s1 = to_numeric(seq1, device)
    s2 = to_numeric(seq2, device)

    H = torch.zeros((n + 1, m + 1), dtype=torch.int32, device=device)
    max_score = 0

    for k in range(2, n + m + 1):
        i_min = max(1, k - m)
        i_max = min(n, k - 1)
        if i_min > i_max: continue

        i_vals = torch.arange(i_min, i_max + 1, dtype=torch.long, device=device)
        j_vals = k - i_vals

        is_match = (s1[i_vals - 1] == s2[j_vals - 1])
        score_diag = torch.where(is_match, match_score, mismatch_score)

        diag = H[i_vals - 1, j_vals - 1] + score_diag
        up = H[i_vals - 1, j_vals] + gap_penalty
        left = H[i_vals, j_vals - 1] + gap_penalty

        vals = torch.clamp(torch.max(torch.max(diag, up), left), min=0)
        H[i_vals, j_vals] = vals.to(torch.int32)

        if vals.numel() > 0:
            local_max = int(torch.max(vals).item())
            if local_max > max_score: max_score = local_max

    return max_score

def needleman_wunsch_optimized(seq1, seq2, match_score=2, mismatch_score=-1, gap_penalty=-2):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0: return 0

    s1 = to_numeric(seq1, device)
    s2 = to_numeric(seq2, device)

    F = torch.zeros((n + 1, m + 1), dtype=torch.int32, device=device)
    
    F[:, 0] = torch.arange(0, (n + 1) * gap_penalty, gap_penalty, dtype=torch.int32, device=device) if n > 0 else 0
    F[0, :] = torch.arange(0, (m + 1) * gap_penalty, gap_penalty, dtype=torch.int32, device=device) if m > 0 else 0

    for k in range(2, n + m + 1):
        i_min = max(1, k - m)
        i_max = min(n, k - 1)
        if i_min > i_max: continue

        i_vals = torch.arange(i_min, i_max + 1, dtype=torch.long, device=device)
        j_vals = k - i_vals

        is_match = (s1[i_vals - 1] == s2[j_vals - 1])
        score_diag = torch.where(is_match, match_score, mismatch_score)

        diag = F[i_vals - 1, j_vals - 1] + score_diag
        up = F[i_vals - 1, j_vals] + gap_penalty
        left = F[i_vals, j_vals - 1] + gap_penalty

        vals = torch.max(torch.max(diag, up), left)
        F[i_vals, j_vals] = vals.to(torch.int32)

    return int(F[n, m].item())
