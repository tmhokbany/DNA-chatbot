"""Train the canonical k-mer + logistic regression classifier from
data/reference_sequences.fasta and save the fitted pipeline to
models/species_identifier.joblib.

Usage:
    python train_model.py [--fasta data/reference_sequences.fasta] [--out models/species_identifier.joblib]
"""

from __future__ import annotations
import argparse
import os
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from dna_identifier.augment import build_training_set
from dna_identifier.model import SequenceIdentifier
from dna_identifier.reference_data import load_reference_sequences

LENGTH_BUCKETS = [(0, 150), (150, 300), (300, 600), (600, 10**9)]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", default="data/reference_sequences.fasta")
    parser.add_argument("--out", default="models/species_identifier.joblib")
    parser.add_argument(
        "--coverage", type=float, default=30.0,
        help="sampling depth per reference (fragments scale with reference length)",
    )
    parser.add_argument(
        "--fragments-per-class", type=int, default=None,
        help="fixed fragment count per organism instead of --coverage",
    )
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()

    references = load_reference_sequences(args.fasta)
    print(f"Loaded {len(references)} reference species from {args.fasta}:")
    for label, seq in references.items():
        print(f"  - {label}: {len(seq)} bp")

    sequences, labels = build_training_set(
        references, fragments_per_class=args.fragments_per_class, coverage=args.coverage
    )
    print(f"\nBuilt {len(sequences)} training fragments (80-1500bp, noisy, both strands).")

    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model = SequenceIdentifier(k=args.k)
    model.fit(X_train, y_train)

    y_pred = [p.label for p in model.predict_many(X_test)]
    acc = accuracy_score(y_test, y_pred)
    print(f"\nHeld-out fragment accuracy: {acc:.3f}")
    for lo, hi in LENGTH_BUCKETS:
        idx = [i for i, s in enumerate(X_test) if lo <= len(s) < hi]
        if idx:
            bucket_acc = accuracy_score([y_test[i] for i in idx], [y_pred[i] for i in idx])
            name = f"{lo}-{hi}bp" if hi < 10**9 else f">={lo}bp"
            print(f"  {name:>12}: {bucket_acc:.3f}  (n={len(idx)})")
    print()
    print(classification_report(y_test, y_pred, zero_division=0))
    print(
        "Note: the chatbot additionally verifies each prediction by aligning it\n"
        "against the reference sequences (dna_identifier/identify.py)."
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    print(f"Saved trained model to {args.out}")

if __name__ == "__main__":
    main()
