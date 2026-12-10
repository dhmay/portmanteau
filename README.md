# portmanteau

Small, portable Python utilities for data analysis: cached downloads, pinned dataset
releases, ROC metrics and plots, Hamming-distance sequence pairs and graphs, styling for plots,
and slide decks built from notebooks.

## Install

Install from a tagged release, choosing the extras you need. Pick a tag from
[releases](https://github.com/dhmay/portmanteau/releases):

```bash
uv add "portmanteau[download,plots] @ git+https://github.com/dhmay/portmanteau@<tag>"
```

Or, if you're feeling lucky, install from main:

```bash
uv add "portmanteau[plots] @ git+https://github.com/dhmay/portmanteau" --branch main
```

If you do that, to grab the latest:

```bash
uv lock --upgrade-package portmanteau && uv sync
```

## Dependencies

The only required dependency is pandas. Importing individual modules incurs additional dependencies.

| Extra      | Modules                                         | Adds                               |
|------------|-------------------------------------------------|------------------------------------|
| `download` | `portmanteau.data.download`                     | pooch                              |
| `releases` | `portmanteau.data.release_cache`                | pooch, pyarrow                     |
| (none)     | `portmanteau.data.work_cache`                   | pyarrow for `fmt="parquet"`; pooch if `$PORTMANTEAU_CACHE` is unset |
| `metrics`  | `portmanteau.metrics.roc`                       | scikit-learn                       |
| `plots`    | `portmanteau.plots.*`                           | matplotlib, seaborn, plotly, scikit-learn |
| `sequence` | `portmanteau.sequence.hamming*`                 | networkx, matplotlib, seaborn      |
| (none)     | `portmanteau.sequence.substitution`             | nothing — the standard library only |
| (none)     | `portmanteau.mhc.netmhcpan`                     | pandas, plus your own netMHCpan install |
| `notebook` | `plots.sankey.display_plotly_html`              | ipython                            |
| `plots` + `sequence` | `plots.cluster_figure`                | networkx as well as matplotlib     |
| `slides`   | `portmanteau.slides.notebook_deck`              | python-pptx, pillow, lxml, nbformat |
| `tcr`      | `portmanteau.tcr.{genes,hla,peptides,germline}`  | tidytcells                         |
| `pgen`     | `portmanteau.tcr.pgen`                          | olga, numpy, pyarrow               |
| `publicdb` | `portmanteau.tcr.publicdb.*`                    | pooch, pyarrow, tidytcells         |
| `repertoires` | `portmanteau.tcr.repertoires.*`              | pooch, pyarrow, tqdm               |


## Usage

**Downloads** are cached, so repeated calls return the local file without using the
network. Pass `known_hash` to verify the contents.

```python
from portmanteau.data.download import fetch, fetch_zip

path = fetch("https://example.org/data.csv", known_hash="sha256:...")  # -> Path
files = fetch_zip("https://example.org/archive.zip")                    # -> list[Path]
```

Files go to the OS cache directory (`~/Library/Caches/portmanteau` on macOS), or to
`$PORTMANTEAU_DATA_DIR` or `dest_dir=` if set.

**Pinned releases.** A `ReleaseCache` turns `<database>/<version>` into a verified local file and
keeps a provenance sidecar beside it, so an analysis can name a release rather than a URL. You
supply the registry; the cache supplies the bookkeeping — hash pinning, a content check that
catches a 404 served as HTML, a no-rehash fast path, and `derived_frame`, which builds a reshaped
table once and rebuilds it only when a contributing release changes.

```python
from portmanteau.data.releases import Release
from portmanteau.data.release_cache import ReleaseCache

RELEASES = {r.name: r for r in [
    Release(database="vdjdb", version="2026-06-03", url="https://.../vdjdb-2026-06-03.zip",
            sha256="9ae7...", member="vdjdb-2026-06-03/vdjdb_full.txt",
            expect_header="antigen.epitope"),
]}
cache = ReleaseCache(RELEASES, root_env="MYPROJECT_CACHE")

path = cache.ensure_release("vdjdb/2026-06-03")          # -> Path, downloaded once
pdf = cache.derived_frame("vdjdb", "trimmed.parquet", build_trimmed)
print(cache.download_log_entry("vdjdb"))                 # a stanza for your download log
```

`root` (or `$root_env`) is the **data root** the cache owns, and it keeps two directories in it —
untrusted downloads and your own derived tables, kept apart but sharing a root:

```
<root>/downloads/vdjdb/2026-06-03/...      cache.cache_root(),  cache.release_dir(spec)
<root>/derived/vdjdb/2026-06-03/...        cache.derived_root(), cache.derived_dir(spec)
```

Leave both out and the root is the OS cache directory. A release with no `sha256` is refused until
you pass `allow_unpinned=True`, which prints the hash to paste back in.

> ⚠️ **Changed in 0.12.0.** `root` used to mean the download directory itself, with `derived/` as
> its *sibling* — so with the default root, derived tables landed in `~/Library/Caches/derived`,
> outside portmanteau's namespace. Downloads now sit one level lower, at
> `<root>/downloads/<db>/<ver>`. A cache built before 0.12.0 is not found and is re-downloaded;
> nothing migrates it. Pass `root=<the old directory>` to keep the old layout.

**Caching slow steps.** `WorkCacher.load_or_build` runs a function that returns a DataFrame once,
writes the result (TSV by default, or parquet), and reads it back on every later call — so a
notebook keeps the code that made a number without paying for it each run. It is for tables that
come from no release, which `derived_frame` cannot cache.

```python
from portmanteau.data.work_cache import WorkCacher

cacher = WorkCacher()                                    # under $PORTMANTEAU_CACHE/derived
pdf = cacher.load_or_build("myproject/scores.tsv", fit_and_score, args=(pdf_train,))
cacher.full_path("myproject/scores.tsv")                 # -> where it lives on disk
```

A sidecar fingerprints the *arguments* (a DataFrame by shape and columns), and a call whose
arguments differ raises instead of loading. ⚠️ Editing the function does **not** expire the cache,
deliberately; pass `regen=True` after a change that matters.

**Bulk TCR repertoire cohorts.** `portmanteau.tcr.repertoires` is a `ReleaseCache` over published
repertoire archives, which are far too large to expand: Emerson 2017 is 19 GB compressed and about
396 GB extracted. Members are read one at a time and cached as parquet, so the archive is
downloaded once and never unzipped.

```python
from portmanteau.tcr.repertoires import emerson
from portmanteau.tcr.repertoires.adaptive import read_adaptive_tsv, iter_adaptive_zip

meta = emerson.load_emerson_metadata()                  # 786 subjects: CMV status, HLA, depth
pdf = emerson.load_emerson_repertoire("P00089")         # one repertoire, REPERTOIRE_SCHEMA columns

pdf = read_adaptive_tsv("run42.tsv.gz")                 # any immunoSEQ export: path, handle or .gz
for name, pdf in iter_adaptive_zip("cohort.zip"):       # one member at a time, never extracted
    ...
```

`read_adaptive_tsv` is the generic entry point — a cohort module contributes only which release
and which member, never how to parse it. It keeps 13 of an export's ~118 columns, so `usecols` is
not an optimisation but the only way to read files that expand 17x.

Rows come back as `tcr`, `cdr3`, `vgene`, `jgene`, `vfamily`, `cdr3len`, `productive` — the same
vocabulary `portmanteau.tcr.publicdb` reshapes into, so a function written against one takes the
other. Set `$PORTMANTEAU_CACHE` to move the cache off the OS cache volume.

**ROC metrics and plots:**

```python
from portmanteau.metrics.roc import compute_roc
from portmanteau.plots.roc import plot_roc, boxplot_and_roc

roc = compute_roc(df, "score", label_col="label", pos_label=1)
roc.auroc, roc.sensitivity_at(0.95), roc.sensitivities_at([0.9, 0.99])

fig, ax = plot_roc(df, "score_a", label="A", add_auroc_to_label=True)
plot_roc(df, "score_b", ax=ax, label="B", ls="--", lw=2)  # extra kwargs style the line
fig, (box_ax, roc_ax) = boxplot_and_roc(df, "score")
```

**Close sequence pairs.** `find_hamming_pairs` returns one row per pair of rows whose sequences
are a given Hamming distance apart, with the differing positions:

```python
from portmanteau.sequence.hamming_pairs import find_hamming_pairs, find_hamming1_pairs, annotate_pairs

# every pair of CDR3s differing at exactly one position
pairs = find_hamming1_pairs(df, "cdr3")

# two positions, and only between rows sharing a V and J gene
pairs = find_hamming_pairs(df, "cdr3", distance=2, group_cols=["vgene", "jgene"])

# at most two positions, adding a hamming_distance column
pairs = find_hamming_pairs(df, "cdr3", distance=2, exact=False)

# carry other columns onto both sides, either afterwards or inline
pairs = annotate_pairs(pairs, df, columns=["peptide", "subject"])          # adds _i and _j columns
pairs = find_hamming1_pairs(df, "cdr3", annotation_columns=["peptide"])    # same, in one call
```

**Across two dataframes**, one sequence from each — two repertoires, a query set against a
reference, a database against a cohort. Pairs inside either frame are never computed:

```python
from portmanteau.sequence.hamming_pairs import find_hamming1_pairs_between, find_hamming_pairs_between

pairs = find_hamming1_pairs_between(df_a, df_b, "cdr3")   # row_i is from df_a, row_j from df_b
pairs = find_hamming_pairs_between(df_a, df_b, "cdr3", distance=2, group_cols=["subject"])
```

This needs its own entry point because `group_cols` can require two rows to *match* on a column
but never to *differ*. ⚠️ Unlike the one-frame search, **the same sequence present in both frames
is a real pair**, at distance 0: excluded by the default `exact=True`, and reported with
`hamming_distance` 0 under `exact=False`.

`examples/example_1hamming.ipynb` walks through all of this on eight hand-checkable sequences.

Pair counts grow **quadratically**: ten times the sequences gives roughly a hundred times the
pairs. `group_cols` is the lever against that, since pairing within each of k groups costs
`k * (n/k)^2` rather than `n^2`. Where the result is still too large to hold,
`iter_hamming_pairs` and `iter_hamming_pairs_between` yield it in chunks, and `max_pairs=` raises
instead of exhausting memory.

**Hamming-1 sequence graphs:**

```python
from portmanteau.sequence.hamming1_graph import build_seq_ham1_graph_and_extract_ccs

df_with_ccs = build_seq_ham1_graph_and_extract_ccs(df, seq_column="cdr3", min_seqs=2)
```

**Substitution scores.** `blosum62` says how often evolution accepts replacing one residue with
another: positive more often than chance, negative less often. Needs nothing beyond the standard
library.

```python
from portmanteau.sequence.substitution import blosum62

blosum62("M", "L")    # 2   a swap seen more often than chance
blosum62("M", "G")    # -3  less often
```

⚠️ It is a **prior, not a prediction**: it speaks to how often a swap appears in aligned protein
families, never to whether a particular protein, peptide or binding partner tolerates it. A
non-standard residue raises `KeyError` rather than scoring.

**Peptide-MHC presentation.** `score_peptides` runs class I netMHCpan on a peptide list and
returns one tidy row per peptide, in input order:

```python
from portmanteau.mhc.netmhcpan import score_peptides

pdf = score_peptides(["NLVPMVATV", "NLVPMVATG"], "HLA-A*02:01")
# peptide allele core score_el rank_el score_ba rank_ba aff_nm bind_level
```

The binary is found at `binary=`, else `$NETMHCPAN`, else `netMHCpan` on `PATH`, and the call
raises naming all three rather than guessing a path. netMHCpan is licensed separately and is not
installed with portmanteau.

⚠️ **Every requested peptide must come back scored, on the requested allele.** A missing row would
read downstream as "does not present" — the wrong answer for the wrong reason — so a shortfall, a
duplicate or a different allele raises instead of returning a smaller frame.

**Plot style:** `portmanteau.plots.style.set_style()` makes the colorblind-safe palette the
default for matplotlib, seaborn and plotly.

**Decks from notebooks.** `portmanteau.slides.notebook_deck` renders an executed notebook as a
pptx, so every number on a slide is produced by code sitting beside the prose describing it, and a
slide is edited by editing a cell. The notebook's headings are the format:

```
# Deck title       the opening section slide (that line only)
## Slide title     one slide
### prep           code whose output is never rendered
### text           markdown, which becomes the bullets
### images         code whose outputs become pictures and tables
### notes          markdown, which becomes the speaker notes
```

In the notebook's first code cell:

```python
from portmanteau.slides.notebook_deck import init_slide_nb
init_slide_nb()
```

and then, from a script:

```python
from portmanteau.slides.notebook_deck import build_deck

build_deck("chapter1.ipynb", out="chapter1.pptx", template="house_style.pptx")
```

`init_slide_nb` exists because a deck is built from what the notebook *displayed*: pandas truncates
a table cell past 50 characters by default, and the abbreviation then appears on the slide looking
deliberate. It also warns if matplotlib is on a backend that will not display figures.

**Several notebooks make one deck**, in the order given, each opening with its own `# ` title as a
section slide - which is how a talk written in chunks is stitched together:

```python
build_deck(["part1.ipynb", "part2.ipynb"], out="talk.pptx")
```

Building the combined deck from the notebooks, rather than merging the separate decks, means every
guard runs over the result and there is no pptx surgery to go wrong.

`template=` takes a **.potx as well as a .pptx**. python-pptx refuses a template outright, though
its layouts and theme are exactly what a deck needs, so the package is relabelled on the way in -
and the kind is read from the content type rather than the extension, since a .potx renamed .pptx
is still a template inside.

Stored outputs are used as they are; nothing is re-executed, so a build takes about a second. The
cost is trusting the last kernel run, and the builder refuses a notebook that cannot have been run
cleanly - any error output, any unexecuted cell, any `### images` cell that produced nothing.

Layout is fixed rather than configurable: bullets left, figures right (one centred, two stacked), a
table instead going full width beneath the bullets. Three figures, a table and a figure together,
text that overflows its box, or a table running off the slide all raise `DeckError` naming the slide
and section - a generated deck fails silently otherwise, and the errors say which cell to change.

**Markdown in bullets.** `**bold**`, `*italic*`, `` `code` `` and `[text](url)` are rendered;
a link becomes a real PowerPoint hyperlink. Three rules are worth knowing before a slide looks
wrong:

- ⚠️ **A literal asterisk in a bullet needs backticks**, or it is read as an emphasis marker —
  `A*02:01` either loses the asterisk or closes a `**bold**` span early. Backticks round it off:
  `` `A*02:01` ``.
- ⚠️ **Put those backticks outside every emphasis span, never inside one.** A code span within
  `**...**` or `*...*` is not recognised, renders its backticks literally, and if it contains an
  asterisk the emphasis parsing breaks and the `**` markers reach the slide ([#14](../../issues/14)).
  Write `` `A*02:01` `` beside the bold text rather than inside it. A `\*` escape is not a
  substitute: it prints the backslash.
- ⚠️ **A fenced code block is flattened to one line of prose** — the fences and newlines are lost
  ([#15](../../issues/15)). Code on a slide has to be a figure: a monospace matplotlib axes under
  `### images`.

Markup does not nest inside a link, and table cells are written from the frame's values, so a
link in a table stays text.

**Tables.** A displayed frame's index becomes the first column, so give it a meaningful index
rather than leaving `0 1 2 3` down the left of the slide.

[`examples/minimal_deck.ipynb`](examples/minimal_deck.ipynb) is a four-slide notebook demonstrating
every layout and markdown rule. It is committed executed, so it builds without being re-run:

```bash
uv run python -c "from portmanteau.slides.notebook_deck import build_deck; \
    build_deck('examples/minimal_deck.ipynb', out='minimal_deck.pptx')"
```

One gotcha it documents: figures are picked up from a cell's *displayed output*, which under a
Jupyter kernel is the inline backend's doing. Forcing a non-interactive backend such as Agg silences
that, and the build then fails with "cell produced no output".

**TCR germline residues and generation probabilities.** `tcr.germline` holds IMGT reference
tables for human TRBV/TRBJ: how many CDR3 residues each gene contributes, and the germline
residues themselves. Gene *name* conversion is `tcr.genes`' job; what `germline` adds on top is
`adaptive_to_imgt_family`, which resolves the ambiguous (`TCRBV06-02/06-03`) and family-level
(`TCRBV20-X`) Adaptive calls that `normalize_gene` rejects - about a fifth of calls in Adaptive
repertoire data.

`tcr.pgen` (extra: `pgen`) wraps OLGA for CDR3 generation probabilities:

```python
from portmanteau.tcr import pgen
pgen.log10_pgen(["CASSLTGDYEQYF"], ["TCRBV05-05"], ["TCRBJ02-05"])
pgen.cached_pgen(df)        # parquet-backed; a (cdr3, v, j) triple is computed once ever
```

An ambiguous or family-level call is **averaged** over its candidate genes, so a vague call does
not score higher than a precise one just for being vague. ⚠️ Leaving both V and J unconstrained
marginalises over them and runs about **+1.3 log10 high** - a different quantity, not an
approximation.

⭐ **OLGA's numba kernels are on by default.** `olga.performance.FastPgen` (olga >= 1.3.0, needs
numba) replaces one hot function and is **exact**: measured over 4000 CDR3s, max
|Δ log10 pGen| was 1.8e-15 - float64 rounding in `log10` - with an identical pGen-zero set and
**171.9 → 4880.7 seq/s, a ~29x speedup**. Nothing opts in. If numba is absent, pGen returns the
same answers slowly after a `RuntimeWarning`; `PORTMANTEAU_PGEN_NO_NUMBA=1` forces the
pure-Python path for debugging.

## Development

```bash
uv sync --all-extras
uv run pytest
```

## License

MIT
