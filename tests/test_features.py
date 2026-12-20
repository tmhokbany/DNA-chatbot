import numpy as np

from dna_identifier.features import KmerFeaturizer

def test_kmer_vector_shape_and_normalization():
    feat = KmerFeaturizer(k=2)
    feat.fit([])
    X = feat.transform(["ACGTACGT", "AAAAAAAA"])
    assert X.shape == (2, 16)
    assert np.allclose(X.sum(axis=1), 1.0)

def test_kmer_counts_aaaa_sequence():
    feat = KmerFeaturizer(k=2)
    feat.fit([])
    X = feat.transform(["AAAA"])
    aa_index = feat.index_["AA"]
    assert X[0, aa_index] == 1.0

def test_canonical_kmers_are_strand_independent():
    from dna_identifier.sequence_utils import reverse_complement

    feat = KmerFeaturizer(k=3, canonical=True)
    feat.fit([])
    seq = "ATGGCGTACCTTAGGCAAT"
    X = feat.transform([seq, reverse_complement(seq)])
    assert X.shape == (2, 32)  # 64 3-mers collapse into 32 strand-pairs
    assert np.allclose(X[0], X[1])

def test_ambiguous_bases_do_not_create_fake_kmers():
    feat = KmerFeaturizer(k=2)
    feat.fit([])
    X = feat.transform(["AANCC"])
    # only AA and CC are real 2-mers; "AC" would only appear if N were deleted
    assert X[0, feat.index_["AC"]] == 0.0
    assert X[0, feat.index_["AA"]] == 0.5
    assert X[0, feat.index_["CC"]] == 0.5

def test_short_sequence_returns_zero_vector():
    feat = KmerFeaturizer(k=4)
    feat.fit([])
    X = feat.transform(["AC"])
    assert X.shape == (1, 256)
    assert X.sum() == 0.0
