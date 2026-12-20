"""Measure end-to-end identification accuracy on simulated sequencing reads.

Unlike `train_model.py`'s held-out score (which only grades the classifier on
fragments drawn the same way as its training data), this grades the whole
pipeline - classifier plus alignment verification - the way a user actually
hits it:

  * reads drawn from anywhere in each reference, at realistic lengths
  * substitutions and indels on top, simulating sequencing error
  * leave-one-out: an organism deleted from the database must NOT come back
    "confirmed", because that's the unknown-sample case that matters most
  * junk input: random DNA must come back "no reliable match"

Usage:
    python benchmark.py [--reads 20] [--quick]
"""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter

from dna_identifier.identify import identify
from dna_identifier.model import SequenceIdentifier
from dna_identifier.reference_data import load_gene_annotations, load_reference_sequences
from dna_identifier.sequence_utils import reverse_complement

# (read length, substitution rate, indel rate)
READ_CONDITIONS = [
    (100, 0.01, 0.000),
    (300, 0.02, 0.005),
    (1000, 0.02, 0.005),
]
# organisms to delete from the database one at a time; a mix of bacteria with
# close relatives still present, and viruses with none
LEAVE_ONE_OUT = [
    "Salmonella enterica",
    "Escherichia coli",
    "Staphylococcus aureus",
    "Dengue virus 2",
    "MERS-CoV Saudi Arabia",
]
LOCATION_TOLERANCE = 10  # bp


def add_noise(seq: str, sub_rate: float, indel_rate: float, rng: random.Random) -> str:
    out = []
    for base in seq:
        r = rng.random()
        if r < indel_rate / 2:
            continue  # deletion
        if r < indel_rate:
            out.append(rng.choice("ACGT"))  # insertion
        if rng.random() < sub_rate:
            out.append(rng.choice([b for b in "ACGT" if b != base]))
        else:
            out.append(base)
    return "".join(out)


def draw_read(ref: str, length: int, rng: random.Random) -> tuple[str, int]:
    """Returns (read, 0-based start). Half the reads come off the minus strand."""
    length = min(length, len(ref))
    start = rng.randint(0, len(ref) - length)
    read = ref[start : start + length]
    if rng.random() < 0.5:
        read = reverse_complement(read)
    return read, start


def benchmark_reads(model, refs, genes, n_reads, rng) -> float:
    print("\n== Reads drawn from anywhere in each reference ==")
    print(f"{'read':>8} {'noise':>16} {'correct':>9} {'location':>9} {'statuses'}")
    accuracies = []
    for length, sub, indel in READ_CONDITIONS:
        correct = located = 0
        statuses: Counter[str] = Counter()
        errors: Counter[str] = Counter()
        for name, ref in refs.items():
            for _ in range(n_reads):
                read, start = draw_read(ref, length, rng)
                result = identify(add_noise(read, sub, indel, rng), model, refs, genes)
                statuses[result.status] += 1
                if result.label == name:
                    correct += 1
                    located += abs(result.location.ref_start - 1 - start) <= LOCATION_TOLERANCE
                else:
                    errors[f"{name} -> {result.label}"] += 1
        total = n_reads * len(refs)
        accuracies.append(correct / total)
        noise = f"{sub:.0%} sub {indel:.1%} indel"
        print(
            f"{length:>7}bp {noise:>16} {correct / total:>8.1%} "
            f"{located / max(correct, 1):>8.1%} {dict(statuses)}"
        )
        for err, count in errors.most_common(3):
            print(f"{'':>35} {count}x {err}")
    return min(accuracies)


def benchmark_leave_one_out(model, refs, genes, n_reads, rng) -> tuple[float, float]:
    """Returns (false confirmation rate, ambiguous rate).

    'confirmed' on a missing organism is a hard failure: the bot named a
    species that isn't the source. 'ambiguous' names the closest relative but
    states outright that it can't tell it apart from others, so it's tracked
    separately rather than counted as a false identification.
    """
    print("\n== Leave-one-out: organism deleted from the database ==")
    print("(must never be 'confirmed' - that would be a false identification)")
    false_confirmations = 0
    ambiguous = 0
    total = 0
    for held_out in LEAVE_ONE_OUT:
        if held_out not in refs:
            continue
        reduced = {k: v for k, v in refs.items() if k != held_out}
        statuses: Counter[str] = Counter()
        labels: Counter[str | None] = Counter()
        for _ in range(n_reads):
            read, _ = draw_read(refs[held_out], 500, rng)
            result = identify(add_noise(read, 0.01, 0.0, rng), model, reduced, genes)
            statuses[result.status] += 1
            labels[result.label] += 1
            total += 1
        false_confirmations += statuses["confirmed"]
        ambiguous += statuses["ambiguous"]
        closest = ", ".join(f"{k}" for k, _ in labels.most_common(2) if k)
        print(f"  {held_out:<24} {dict(statuses)}  closest: {closest or 'none'}")
    total = max(total, 1)
    print(f"  falsely CONFIRMED: {false_confirmations / total:.1%}   "
          f"flagged ambiguous (names a relative, but says so): {ambiguous / total:.1%}")
    return false_confirmations / total, ambiguous / total


def benchmark_junk(model, refs, genes, rng) -> float:
    print("\n== Junk input (must be 'no reliable match') ==")
    junk = {
        "random DNA, 500bp": "".join(rng.choice("ACGT") for _ in range(500)),
        "random DNA, 150bp": "".join(rng.choice("ACGT") for _ in range(150)),
        "GC-rich random, 400bp": "".join(rng.choice("GGGCCCAT") for _ in range(400)),
        "poly-AT, 300bp": "AT" * 150,
        "homopolymer, 200bp": "A" * 200,
    }
    wrong = 0
    for name, seq in junk.items():
        result = identify(seq, model, refs, genes)
        ok = result.status == "no_match"
        wrong += not ok
        verdict = "ok" if ok else f"LEAKED as {result.label} [{result.status}]"
        print(f"  {name:<24} {verdict}")
    return wrong / len(junk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/species_identifier.joblib")
    parser.add_argument("--fasta", default="data/reference_sequences.fasta")
    parser.add_argument("--gene-annotations", default="data/gene_annotations.json")
    parser.add_argument("--reads", type=int, default=20, help="reads per organism per condition")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    model = SequenceIdentifier.load(args.model)
    refs = load_reference_sequences(args.fasta)
    genes = load_gene_annotations(args.gene_annotations)
    rng = random.Random(args.seed)
    started = time.time()

    print(f"{len(refs)} reference organisms, {args.reads} reads each per condition")

    print("\n== Full-length references (the easy case: must all be exact) ==")
    exact = 0
    for name, ref in refs.items():
        result = identify(ref, model, refs, genes)
        ok = result.label == name and result.location.percent_identity >= 99.0
        exact += ok
        if not ok:
            print(f"  FAILED {name} -> {result.label} [{result.status}]")
    print(f"  {exact}/{len(refs)} identified exactly")

    worst_read_acc = benchmark_reads(model, refs, genes, args.reads, rng)
    false_confirm, ambiguous_rate = benchmark_leave_one_out(model, refs, genes, args.reads, rng)
    junk_leak = benchmark_junk(model, refs, genes, rng)

    print(f"\n== Summary ({time.time() - started:.0f}s) ==")
    checks = [
        ("all references identified exactly", exact == len(refs)),
        ("worst read accuracy >= 95%", worst_read_acc >= 0.95),
        ("no false confirmations of unknown organisms", false_confirm == 0.0),
        ("unknown organisms rarely even flagged ambiguous", ambiguous_rate <= 0.10),
        ("no junk sequence identified", junk_leak == 0.0),
    ]
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
    print("ALL CHECKS PASSED" if all(p for _, p in checks) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
