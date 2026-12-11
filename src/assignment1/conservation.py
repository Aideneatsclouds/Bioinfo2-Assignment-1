import json
import math
from pathlib import Path
from typing import Any

MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_PENALTY = -2


def pairwise_align_global(
    seq_a: str,
    seq_b: str,
    match: int = MATCH_SCORE,
    mismatch: int = MISMATCH_SCORE,
    gap: int = GAP_PENALTY,
) -> tuple[str, str, int]:
    """Needleman-Wunsch global pairwise alignment returning (aligned_a, aligned_b, score)."""
    n = len(seq_a)
    m = len(seq_b)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap
        trace[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = j * gap
        trace[0][j] = "L"

    for i in range(1, n + 1):
        a_char = seq_a[i - 1]
        for j in range(1, m + 1):
            b_char = seq_b[j - 1]
            sub_score = match if a_char == b_char else mismatch
            diag = dp[i - 1][j - 1] + sub_score
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap

            best = max(diag, up, left)
            dp[i][j] = best
            if best == diag:
                trace[i][j] = "D"
            elif best == up:
                trace[i][j] = "U"
            else:
                trace[i][j] = "L"

    aligned_a: list[str] = []
    aligned_b: list[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = trace[i][j]
        if i > 0 and j > 0 and move == "D":
            aligned_a.append(seq_a[i - 1])
            aligned_b.append(seq_b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == "U"):
            aligned_a.append(seq_a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(seq_b[j - 1])
            j -= 1

    return "".join(reversed(aligned_a)), "".join(reversed(aligned_b)), dp[n][m]


def _merge_aligned_pair_into_msa(
    msa: list[str],
    anchor_idx: int,
    aligned_anchor: str,
    aligned_other: str,
) -> list[str]:
    """Merge an aligned (anchor, other) pair into an existing MSA by inserting gaps consistently."""
    current_anchor = msa[anchor_idx]
    expanded_msa = [""] * len(msa)
    new_other: list[str] = []

    cur_pos = 0
    for a_ch, o_ch in zip(aligned_anchor, aligned_other):
        if a_ch != "-":
            # Advance current_anchor until we hit the next non-gap residue
            while cur_pos < len(current_anchor) and current_anchor[cur_pos] == "-":
                for r_idx in range(len(msa)):
                    expanded_msa[r_idx] += msa[r_idx][cur_pos]
                new_other.append("-")
                cur_pos += 1

            for r_idx in range(len(msa)):
                expanded_msa[r_idx] += msa[r_idx][cur_pos] if cur_pos < len(msa[r_idx]) else "-"
            new_other.append(o_ch)
            cur_pos += 1
        else:
            # Gap introduced in anchor during pairwise alignment -> insert '-' in all existing MSA rows
            for r_idx in range(len(msa)):
                expanded_msa[r_idx] += "-"
            new_other.append(o_ch)

    while cur_pos < len(current_anchor):
        for r_idx in range(len(msa)):
            expanded_msa[r_idx] += msa[r_idx][cur_pos]
        new_other.append("-")
        cur_pos += 1

    expanded_msa.append("".join(new_other))
    return expanded_msa


def build_msa(sequences: list[str]) -> list[str]:
    """Build a multiple sequence alignment (centre-star using own global pairwise aligner)."""
    cleaned = [seq.strip().upper() for seq in sequences if seq and seq.strip()]
    if not cleaned:
        return []
    if len(cleaned) == 1:
        return cleaned

    # Pick sequence with highest total pairwise score to all others as the centre sequence
    best_center_idx = 0
    best_total_score = -10**12
    for i, seq_i in enumerate(cleaned):
        total = 0
        for j, seq_j in enumerate(cleaned):
            if i == j:
                continue
            _, _, sc = pairwise_align_global(seq_i, seq_j)
            total += sc
        if total > best_total_score:
            best_total_score = total
            best_center_idx = i

    msa = [cleaned[best_center_idx]]
    for j, seq_j in enumerate(cleaned):
        if j == best_center_idx:
            continue
        aln_center, aln_other, _ = pairwise_align_global(msa[0], seq_j)
        msa = _merge_aligned_pair_into_msa(msa, 0, aln_center, aln_other)

    max_len = max(len(row) for row in msa)
    return [row.ljust(max_len, "-") for row in msa]


def sp_score(
    alignment: list[str],
    match: int = MATCH_SCORE,
    mismatch: int = MISMATCH_SCORE,
    gap: int = GAP_PENALTY,
) -> int:
    """Compute sum-of-pairs score across all column pairs in a multiple sequence alignment."""
    if not alignment or len(alignment) < 2:
        return 0
    aln_len = len(alignment[0])
    num_seqs = len(alignment)
    total = 0

    for col_idx in range(aln_len):
        col = [seq[col_idx] for seq in alignment]
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                a, b = col[i], col[j]
                if a == "-" and b == "-":
                    continue
                if a == "-" or b == "-":
                    total += gap
                elif a == b:
                    total += match
                else:
                    total += mismatch
    return total


def column_entropy(column: str | list[str]) -> float:
    """Compute Shannon entropy of a single alignment column in bits, ignoring gaps ('-')."""
    residues = [ch for ch in column if ch != "-"]
    if not residues:
        return 0.0
    counts: dict[str, int] = {}
    for ch in residues:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(residues)
    entropy = 0.0
    for count in counts.values():
        p = count / n
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def conservation_score(alignment: list[str], max_gap_fraction: float = 0.5) -> float:
    """Return family conservation score (1 - H / log2(20)) averaged over columns with <= 50% gaps."""
    if not alignment:
        return 0.0
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    max_entropy = math.log2(20)
    scores: list[float] = []

    for col_idx in range(aln_len):
        col = [seq[col_idx] for seq in alignment]
        gap_fraction = sum(1 for ch in col if ch == "-") / num_seqs
        if gap_fraction <= max_gap_fraction:
            h = column_entropy(col)
            c = max(0.0, min(1.0, 1.0 - (h / max_entropy)))
            scores.append(c)

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def per_column_conservation(alignment: list[str]) -> list[dict[str, float | int]]:
    """Return per-column gap fraction, entropy (bits), and conservation score for plotting."""
    if not alignment:
        return []
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    max_entropy = math.log2(20)
    rows: list[dict[str, float | int]] = []

    for col_idx in range(aln_len):
        col = [seq[col_idx] for seq in alignment]
        gap_frac = sum(1 for ch in col if ch == "-") / num_seqs
        h = column_entropy(col)
        c = max(0.0, min(1.0, 1.0 - (h / max_entropy)))
        rows.append(
            {
                "position": col_idx + 1,
                "gap_fraction": round(gap_frac, 4),
                "entropy_bits": round(h, 4),
                "conservation": round(c, 4),
            }
        )
    return rows


def analyze_all_families(
    bundle_path: str | Path = "data/mapk1_assignment1/dataset_bundle.json",
    output_path: str | Path = "data/mapk1_assignment1/conservation_results.json",
) -> dict[str, Any]:
    """Align all 21 protein families from cache and save conservation results."""
    in_file = Path(bundle_path)
    with in_file.open("r", encoding="utf-8") as f:
        bundle = json.load(f)

    families = bundle.get("families", {})
    results: dict[str, Any] = {
        "retrieval_date": bundle.get("retrieval_date"),
        "seed_protein": bundle.get("seed_protein"),
        "proteins": {},
    }

    for gene, species_dict in families.items():
        species_names = list(species_dict.keys())
        seqs = [species_dict[sp]["sequence"] for sp in species_names]
        msa = build_msa(seqs)
        score_sp = sp_score(msa)
        fam_conservation = conservation_score(msa)
        col_stats = per_column_conservation(msa)

        results["proteins"][gene] = {
            "num_species": len(seqs),
            "species": species_names,
            "alignment_length": len(msa[0]) if msa else 0,
            "sp_score": score_sp,
            "conservation_score": round(fam_conservation, 6),
            "aligned_sequences": [
                {"species": sp, "aligned_seq": aln_seq}
                for sp, aln_seq in zip(species_names, msa)
            ],
            "columns": col_stats,
        }
        print(
            f"  {gene:8s} | species={len(seqs)} | aln_len={len(msa[0]) if msa else 0:4d} "
            f"| SP={score_sp:7d} | conservation={fam_conservation:.4f}"
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    # Quick sanity checks from the assignment prompt
    ex_aln = ["GA-TT", "GACTT", "GA-TA"]
    print("Example SP score (expect 14):", sp_score(ex_aln))
    print("Example column entropy K,K,V:", round(column_entropy(["K", "K", "V"]), 4))
    print("Running MSA & conservation across all 21 families...")
    analyze_all_families()