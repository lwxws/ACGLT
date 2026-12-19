"""Compute sequence identity with the full-alignment rule used in Table S5."""

import argparse


AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def identity_counts(first: str, second: str) -> tuple[int, int]:
    """Return exact matches and full columns for the best global alignment.

    The score is +1 for a match, 0 for a mismatch, 0 per terminal gap
    residue and -10 per internal gap residue. Score ties favour more exact
    matches and then fewer columns. Terminal gaps count towards the length.
    """
    first, second = first.strip().upper(), second.strip().upper()
    if not first or not second or (set(first) | set(second)) - AMINO_ACIDS:
        raise ValueError("Supply two nonempty sequences using standard one-letter amino acid codes")

    previous = [(0, 0, -j) for j in range(len(second) + 1)]
    for i, first_residue in enumerate(first, 1):
        current = [(0, 0, -i)]
        gap_in_first = 0 if i == len(first) else -10
        for j, second_residue in enumerate(second, 1):
            gap_in_second = 0 if j == len(second) else -10
            match = int(first_residue == second_residue)
            score, matches, neg_columns = previous[j - 1]
            diagonal = (score + match, matches + match, neg_columns - 1)
            score, matches, neg_columns = previous[j]
            up = (score + gap_in_second, matches, neg_columns - 1)
            score, matches, neg_columns = current[j - 1]
            left = (score + gap_in_first, matches, neg_columns - 1)
            current.append(max(diagonal, up, left))
        previous = current

    _, matches, neg_columns = previous[-1]
    return matches, -neg_columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    matches, columns = identity_counts(args.first, args.second)
    print(f"{matches}/{columns} ({matches / columns:.2%})")


if __name__ == "__main__":
    main()
