"""Combines the k-mer classifier with alignment against the real reference
sequences, so the final answer is checked against actual sequence data
instead of resting on a composition-based guess.

1. The classifier ranks every organism by k-mer composition.
2. The query is aligned to the classifier's top candidates plus whichever
   references share the most exact 11-mers with it (a cheap BLAST-like
   prefilter that catches cases the classifier ranks too low).
3. The best-scoring alignment decides the answer, graded on how far it beats
   the runner-up rather than on absolute identity alone:
     - >= 95% identity over >= 80% of the query, and >= 5 identity points
       clear of the next-best reference: confirmed match.
     - >= 95% identity over >= 80% of the query, but another reference is
       within 1 point: ambiguous. Short reads from conserved 16S regions can
       be identical across species.
     - >= 90% identity over >= 50% of the query: related. The closest organism
       in the database, but probably a different species/strain/genotype -
       or the same one read too noisily to call.
     - anything weaker: no reliable match. Most likely an organism outside
       the database, so no species name is claimed.

Why a margin and not just identity: sequencing error pushes a read's identity
down no matter which organism it came from, so a fixed bar (even the standard
98.7% 16S species threshold) rejects correct calls on noisy reads. How far the
best reference beats the next one is far less sensitive to read quality.
Measured on simulated reads (see benchmark.py), the margin rule names the
species on ~79% of correctly-identified reads versus ~24% for a 98.7% bar,
while *halving* false identifications of organisms missing from the database.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .locate import LocationMatch, locate, seed_hits
from .model import Prediction, SequenceIdentifier

CONFIRMED_IDENTITY = 95.0
CONFIRMED_COVERAGE = 80.0
# Identity points the best reference must beat the runner-up by.
CONFIRMED_MARGIN = 5.0
RELATED_IDENTITY = 90.0
RELATED_COVERAGE = 50.0
# Alignments within this many identity points of the best are reported as
# indistinguishable (e.g. 16S of E. coli vs Salmonella differ by only ~3%).
AMBIGUITY_MARGIN = 1.0
# References sharing fewer than this fraction of the best reference's seeds
# can't win the alignment, so they're not worth aligning.
MIN_SEED_FRACTION = 0.1

@dataclass
class Identification:
    status: str  # "confirmed", "ambiguous", "related" or "no_match"
    label: str | None  # best organism, None when status is "no_match"
    location: LocationMatch | None
    classifier: Prediction
    alignments: list[tuple[str, LocationMatch]] = field(default_factory=list)  # best first
    close_alternatives: list[str] = field(default_factory=list)
    # identity points over the runner-up reference; None when nothing else
    # aligned at all, i.e. an uncontested match
    margin: float | None = None

    @property
    def agrees_with_classifier(self) -> bool:
        return self.label == self.classifier.label

def _grade(loc: LocationMatch, margin: float | None) -> str:
    if loc.percent_identity >= CONFIRMED_IDENTITY and loc.query_coverage >= CONFIRMED_COVERAGE:
        if margin is None or margin >= CONFIRMED_MARGIN:
            return "confirmed"
        if margin < AMBIGUITY_MARGIN:
            return "ambiguous"
    if loc.percent_identity >= RELATED_IDENTITY and loc.query_coverage >= RELATED_COVERAGE:
        return "related"
    return "no_match"

def identify(
    seq: str,
    model: SequenceIdentifier,
    references: dict[str, str],
    gene_annotations: dict[str, list[dict]] | None = None,
    n_classifier_candidates: int = 3,
    n_seed_candidates: int = 3,
) -> Identification:
    pred = model.predict(seq, top_n=max(3, n_classifier_candidates))

    seeds = {name: seed_hits(seq, ref) for name, ref in references.items()}
    by_seeds = sorted(seeds, key=seeds.get, reverse=True)
    min_seeds = MIN_SEED_FRACTION * seeds[by_seeds[0]] if by_seeds else 0

    candidates = [name for name, _ in pred.top_matches[:n_classifier_candidates]]
    for name in by_seeds[:n_seed_candidates]:
        if name not in candidates:
            candidates.append(name)
    candidates = [
        name for name in candidates
        if name in references and (seeds[name] >= min_seeds or name == by_seeds[0])
    ]

    alignments = []
    for name in candidates:
        loc = locate(seq, references[name], genes=(gene_annotations or {}).get(name))
        if loc is not None:
            alignments.append((name, loc))
    # score already rewards both identity and aligned length
    alignments.sort(key=lambda item: item[1].score, reverse=True)

    if not alignments:
        return Identification("no_match", None, None, pred)

    best_name, best_loc = alignments[0]
    # Only references covering a comparable stretch of the query compete; one
    # matching a short conserved patch isn't a rival identification.
    rivals = [
        loc.percent_identity
        for _, loc in alignments[1:]
        if loc.query_coverage >= best_loc.query_coverage - 10
    ]
    margin = best_loc.percent_identity - max(rivals) if rivals else None

    status = _grade(best_loc, margin)
    close = [
        name
        for name, loc in alignments[1:]
        if loc.percent_identity >= best_loc.percent_identity - AMBIGUITY_MARGIN
        and loc.query_coverage >= best_loc.query_coverage - 10
    ]
    return Identification(
        status=status,
        label=best_name if status != "no_match" else None,
        location=best_loc,
        classifier=pred,
        alignments=alignments,
        close_alternatives=close,
        margin=round(margin, 1) if margin is not None else None,
    )
