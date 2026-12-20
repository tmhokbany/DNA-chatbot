import random

from dna_identifier.augment import build_training_set
from dna_identifier.identify import identify
from dna_identifier.model import SequenceIdentifier

_rng = random.Random(3)
REFERENCES = {name: "".join(_rng.choice("ACGT") for _ in range(3000)) for name in ("A", "B", "C")}
# D is 92% identical to A: a "relative" of A
_d = list(REFERENCES["A"])
for i in range(0, len(_d), 12):
    _d[i] = "G" if _d[i] != "G" else "T"
RELATIVE_OF_A = "".join(_d)

def _model():
    seqs, labels = build_training_set(REFERENCES, fragments_per_class=60, min_len=100, max_len=400)
    return SequenceIdentifier(k=4).fit(seqs, labels)

MODEL = _model()

def test_exact_fragment_is_confirmed_at_right_location():
    result = identify(REFERENCES["B"][1000:1400], MODEL, REFERENCES)
    assert result.status == "confirmed"
    assert result.label == "B"
    assert result.location.ref_start == 1001
    assert result.location.ref_end == 1400

def test_relative_is_reported_as_related_not_confirmed():
    result = identify(RELATIVE_OF_A[500:1100], MODEL, REFERENCES)
    assert result.status == "related"
    assert result.label == "A"

def test_unrelated_sequence_is_no_match():
    junk = "".join(random.Random(99).choice("ACGT") for _ in range(400))
    result = identify(junk, MODEL, REFERENCES)
    assert result.status == "no_match"
    assert result.label is None

def test_noisy_read_still_confirmed_when_clearly_closest():
    """Sequencing noise drags identity down, but the right organism still wins
    by a wide margin, so the species should still be named."""
    read = list(REFERENCES["C"][800:1600])
    for i in range(0, len(read), 25):  # 4% substitutions
        read[i] = "A" if read[i] != "A" else "G"
    result = identify("".join(read), MODEL, REFERENCES)
    assert result.label == "C"
    assert result.status == "confirmed"
    assert result.location.percent_identity < 98.7  # would fail a fixed-identity bar
    assert result.margin is None or result.margin >= 5.0

def test_identical_references_are_ambiguous():
    refs = dict(REFERENCES, A_copy=REFERENCES["A"])
    result = identify(REFERENCES["A"][200:600], MODEL, refs)
    assert result.status == "ambiguous"
    assert set([result.label] + result.close_alternatives) >= {"A", "A_copy"}
