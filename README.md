# SeqBot: a ML DNA Sequence Chatbot Identifier

A chatbot that reads a raw DNA sequence (or FASTA record) and predicts which
organism it most likely came from, using a scikit-learn classifier trained
on k-mer composition features. It then verifies that prediction by aligning
the sequence against the actual reference sequences, and reports *where* it
matches and how confident the match really is. Available as both a terminal
chatbot and a Streamlit web chat UI.

```
you> uucuaauuuacacaaacuuuaagaagauuuuaauugcacuuuuaacc...
SeqBot: 'pasted sequence': 400 bp, GC content 38.0%
Best match: MERS-CoV Saudi Arabia  (confirmed by alignment)
Location: reference positions 22001-22400 of 30119 bp (+ strand), 100.0% identity over 100.0% of the query
Falls within: spike glycoprotein S
K-mer classifier top matches:
    MERS-CoV Saudi Arabia         99.9%
    Dengue virus 3                 0.0%
    Dengue virus 1                 0.0%
```

## How does it work

1. **Reference data**: (`data/reference_sequences.fasta`) — one real NCBI
   RefSeq reference per organism: the 16S rRNA gene for 15 bacterial
   species (including *Brucella melitensis*), the complete ~10.7kb genome
   for all four Dengue virus serotypes, and the complete ~30.1kb genome for
   MERS-CoV (the Saudi Arabia isolate, HCoV-EMC/2012). See
   [`data/SOURCES.md`](data/SOURCES.md) for exact accessions and why
   viruses are represented differently (no 16S gene in an RNA virus).
2. **Augmentation**: (`dna_identifier/augment.py`) — since there's only one
   reference sequence per organism, each one is cut into many randomized
   fragments to simulate real partial sequencing reads: 80–1500bp
   (log-uniform), random start and strand, 0–3% substitutions and 0–1%
   indels. The fragment count scales with reference length (~30x coverage),
   so the 10–30kb viral genomes are sampled as densely as a 1.5kb 16S gene.
3. **Features**: (`dna_identifier/features.py`) — every fragment is converted
   into a normalized *canonical* 6-mer frequency vector (each k-mer merged
   with its reverse complement, 2080 features), so a read gives the same
   vector whichever strand it was sequenced from. K-mers spanning an
   ambiguous base (N etc.) are skipped rather than spliced together.
4. **Model**: (`dna_identifier/model.py`) — a multinomial
   `LogisticRegression` on square-root k-mer frequencies, wrapped in a
   scikit-learn `Pipeline` so featurization and prediction travel together
   in one saved artifact.
5. **Alignment verification + genome location**: (`dna_identifier/identify.py`,
   `dna_identifier/locate.py`) — the classifier's top candidates, plus the
   references sharing the most exact 11-mers with the query, are locally
   aligned against the query (Biopython `PairwiseAligner`, both strands,
   BLAST-style seed-and-extend so it stays fast on 30kb genomes). The
   best alignment decides the answer:
   - **confirmed**: ≥95% identity over ≥80% of the query, *and* ≥5 identity
     points clear of the next-best reference
   - **ambiguous**: matches well, but another reference is within 1 point
     (short reads from conserved 16S regions can be identical across species)
   - **related**: ≥90% identity over ≥50% of the query. The closest organism
     known, but probably a different species/strain, or a noisy read
   - **no reliable match**: anything weaker. No species name is claimed.

   The deciding signal is the **margin** over the runner-up, not absolute
   identity. Sequencing error drags a read's identity down whichever organism
   it came from, so a fixed bar (even the standard 98.7% 16S species
   threshold) rejects correct calls on noisy reads: it named the species on
   only 24% of correctly-identified reads. Going by margin names it on 79%,
   while *halving* false identifications of organisms missing from the
   database.

   It reports the matched start/end coordinates, percent identity (BLAST-style,
   gaps counted), query coverage, and (for the viral genomes, via
   `data/gene_annotations.json`) which annotated gene/protein the match
   falls inside, e.g. "envelope protein E" or "spike glycoprotein S".
6. **Chat interfaces**: `chatbot.py` (terminal) and `app.py` (Streamlit)
   both call the same `dna_identifier` package, so predictions and location
   output are identical in either UI.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
```

The trained model isn't committed to the repo (it's a generated binary that
doesn't belong in version control), so that last step is required before the
chatbot will run. It builds the augmented training set, fits the classifier,
prints a held-out accuracy report, and saves the pipeline to
`models/species_identifier.joblib`. Re-run it any time after editing
`data/reference_sequences.fasta` or the augmentation parameters.

## Setup in VS Code

1. **Open the folder.** `File > Open Folder...` and pick the `DNA-chatbot`
   project folder. VS Code needs to see `chatbot.py`,
   `requirements.txt`, etc. directly inside the opened folder.
2. **Install the Python extension** This gives you the interpreter picker, the Testing panel, and inline
   run/debug buttons.
3. **Create the virtual environment from VS Code's integrated terminal**
   (`` Ctrl+` `` or `Terminal > New Terminal`):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Point VS Code at that venv.** Open the Command Palette
   (`Cmd+Shift+P`), run `Python: Select Interpreter`, and choose the one
   listed under `./venv/bin/python` (VS Code usually suggests it
   automatically once `venv/` exists). It's working when the Python version in the bottom
   status bar shows the venv path, not a system Python.
5. **Train the model in VS Code's terminal**:
   ```bash
   python train_model.py
   ```
6. **Run it.** Either keep using the integrated terminal (`python
   chatbot.py`, `streamlit run app.py`), or open `chatbot.py` and click the
   ▷ "Run Python File" button in the top-right of the editor — same thing,
   one click. Streamlit specifically needs the terminal (`streamlit run
   app.py`), since the ▷ button runs a file with plain `python`, not
   through Streamlit's launcher.
7. **(Optional) Debugging.** Set a breakpoint by clicking left of a line
   number in `chatbot.py`, then `Run > Start Debugging` (`F5`) instead of
   the ▷ button — useful if you want to step through what happens when a
   sequence comes in, e.g. for a Q&A after a demo.

If `python3` isn't found at all, install Python 3.10+ from
[python.org](https://www.python.org/downloads/) first (VS Code doesn't
bundle a Python interpreter, it just drives whichever one is installed).

## Chat - terminal

```bash
python chatbot.py
```

Paste raw bases (DNA, or RNA with U, which is converted to T), a full FASTA
record, or a path to a `.fasta` file. Type
`help` for commands, `quit` to exit.

## Chat — web UI

```bash
streamlit run app.py
```

Opens a browser-based chat interface backed by the same trained model —
this is the better option for a live demo, since it looks like a normal
chat app rather than a terminal.

## Run the tests

```bash
pytest
```

22 tests covering feature extraction (including strand independence),
sequence utilities, model training/save/load, alignment correctness, and the
confirmed / ambiguous / related / no-match grading.

## Accuracy

```bash
python benchmark.py
```

`benchmark.py` grades the whole pipeline the way a user actually hits it, on
simulated reads drawn from anywhere in each reference with sequencing noise
on top. (`train_model.py`'s held-out score only grades the classifier on
fragments drawn the same way as its own training data, which flatters it.)

| Read length | Noise | Correct organism | Location within 10bp | Species named outright |
|---|---|---|---|---|
| 100bp | 1% substitutions | 96.2% | 100% | 70% |
| 300bp | 2% subs + 0.5% indels | 99.4% | 100% | 80% |
| 1000bp | 2% subs + 0.5% indels | 100% | 100% | 85% |
| full reference | none | 20/20 | 20/20 | 20/20 |

"Species named outright" is the share graded **confirmed**; the rest are
reported as "related" or "ambiguous" rather than guessed at.

The original RandomForest model scored 53% / 89% / 92% on comparable reads,
misclassified the full Dengue 2 and Dengue 4 genomes as Dengue 1, and gave
under 50% confidence even on exact copies of its own references.

With an organism *removed* from the database (simulating an unknown sample),
**none** of its reads are reported as "confirmed". Removed bacteria come back
as "related" to their nearest relative (~8% as "ambiguous", which names the
relative but states it can't tell them apart), and removed viruses and random
DNA come back as "no reliable match".

Most remaining errors are short reads from E. coli / Salmonella /
Klebsiella, whose 16S genes are ~97% identical. That's a known biological
limit of 16S, not a model bug.

## Organisms this model knows

**Bacteria** (16S rRNA gene): Escherichia coli, Bacillus subtilis,
Staphylococcus aureus, Pseudomonas aeruginosa, Salmonella enterica,
Streptococcus pyogenes, Lactobacillus acidophilus, Mycobacterium
tuberculosis, Clostridioides difficile, Enterococcus faecalis, Vibrio
cholerae, Klebsiella pneumoniae, Helicobacter pylori, Listeria
monocytogenes, Brucella melitensis.

**Viruses** (complete genome): Dengue virus 1, Dengue virus 2, Dengue virus
3, Dengue virus 4, MERS-CoV (Saudi Arabia).

Anything else is reported as "related" (closest relative in the database) or
"no reliable match", based on alignment identity, rather than being
force-matched to one of these. The k-mer classifier's own probabilities are
still shown, but they're relative to these 20 organisms only. A high
classifier percentage on an unknown sequence means nothing, so go by the
alignment verdict.

## Limitations

This is a learning/demo project, not a diagnostic or research tool:

- Only 20 organisms, one reference sequence each. Real-world diversity
  within a species/serotype (or misidentified NCBI records) isn't
  represented.
- The training fragments are all derived from a single sequence per
  organism, so accuracy numbers reflect augmented-fragment classification,
  not independent biological replicates.
- Alignment verification only compares against these 20 references. A
  "related" verdict means "closest of the 20", not a real identification.
- 16S rRNA can't always separate closely related species (e.g. E. coli vs
  Salmonella vs Klebsiella, or Shigella vs E. coli), especially from short
  reads. The bot flags these as "ambiguous" when it can tell.
- For real species/strain identification from sequencing data, BLAST the
  sequence against NCBI's curated databases (see the companion
  [16S-rRNA-pipeline](https://github.com/tmhokbany/16S-rRNA-pipeline) repo
  for a full trim/assemble/cluster pipeline that hands off to BLAST).
