---
name: dftk
description: Use the dftk command-line toolkit to inspect, filter, join, reshape, summarise, test, fit and plot tabular data (TSV or parquet) from the shell, in pipelines, Makefiles or Snakemake rules. Use when a task involves dftk, or when tabular analysis should be done with shell commands rather than a Python script.
---

# dftk

`dftk` is a single CLI with one subcommand per operation on a table:

```text
dftk <command> [DATAFILE] [options]
```

Every data command reads one table (TSV or `.parquet`) and writes one table.
Install: `uv tool install dataframe-toolkit` (or `pip install dataframe-toolkit`).

This file covers what `--help` does not make obvious. For any command's full
options and worked examples, run `dftk <command> --help`. The help is
authoritative and up to date with the installed version; read it before
using a command for the first time.

## Rules that prevent silent mistakes

1. **Put DATAFILE first**, straight after the command name:
   `dftk stat data.tsv -c x`. Many options take a variable number of values
   (`-c`, `-g`, `--select`, `--drop` …), so a trailing filename is swallowed
   as one more column name, and dftk then reads stdin instead. `-o` also takes
   an optional value, so `dftk stat -c x -o data.tsv` *writes* to `data.tsv`.
2. **Piping between dftk commands uses a bare `-o`**: end a command with
   `-o` and leave DATAFILE out of the next one (or give `-`).
   ```bash
   dftk query data.tsv -q "score > 0" -o | dftk stat -c score -g group
   ```
   A bare `-o` writes a temporary parquet file and prints only its *path*;
   the next command sees a parquet path on stdin, loads that file and deletes
   it. Don't write the older `...` marker for DATAFILE: zsh with Oh My Zsh
   turns an unquoted `...` into `../..`.
3. **Plain TSV piping** also works, without `-o` upstream:
   `dftk dataset tips | dftk print`. Prefer `-o |` between dftk commands: it
   keeps column types exact and is faster. In `merge`, stdin can be either
   side: `-l - -r right.tsv` or `-l left.tsv -r -`.
4. **Missing values are written as empty TSV fields**, not `NaN`/`NA`.
   When parsing dftk output in other tools, treat an empty field as missing.
5. **Plots need `-f FILE`** (`.png`, `.pdf`, `.svg`). Without it, dftk
   tries to open a window: with no display it prints a warning, writes
   nothing and still exits 0; with X forwarding it blocks until the window
   is closed.
6. **Check exit statuses**: a failing dftk step exits non-zero with an
   `Input error: …` message on stderr. In a pipe, later steps then fail with
   `'...' expects a .parquet path on stdin, got ''`; the *first* error is the
   real one. Use `set -o pipefail` in shell scripts (Snakemake does this by
   default).
7. **Integer columns with empty cells become float** with the default
   reader (`10` → `10.0`; IDs such as `007` become `7`). Read TSV with
   `--backend duckdb` to keep them integer (`Int64`) and IDs as text, e.g.
   when converting to parquet. For a spreadsheet export, do it with
   `cleannames`, which also fixes headers such as `Sample ID` or `GC %`:
   `dftk cleannames data.tsv --backend duckdb -o data.parquet`. Parquet keeps
   the types, so later steps need no option.
   For a column that is already float, `--cast COL:Int64` turns it back;
   `--cast COL:str` makes numbers text (e.g. cluster numbers as categories).
   `--digits N` writes such columns in exponent form (`2.49e+08`) and warns.

## Output modes (`-o`, on every data command)

| Form | Writes | Prints to stdout |
|------|--------|------------------|
| no `-o` | TSV to stdout | the table |
| `-o` | temp parquet in `$DFTK_TMPDIR` | its path (read by the next command) |
| `-o FILE.parquet` | named parquet, kept | its path |
| `-o FILE` (any other extension) | TSV file | nothing |

`DFTK_TMPDIR` defaults to `$TMPDIR/dftk` (usually `/tmp/dftk`). Temp files
left by an interrupted pipe are removed with `dftk clean`.

## Options shared by every data command

Input: `--prequery EXPR` (filter rows right after reading), `--noheader`
(columns become `V1, V2, …`; the output still gets a header unless
`--removeheader`, and `--move V1:chr …` names them), `--delimiter`,
`--readasobject COL…` (keep values like IDs as strings).

Output, applied after the command's own work: `--select COL… [+]` (choose
and order columns; globs allowed; a trailing `+` keeps the remaining
columns; a name that is not a column is an error), `--drop COL…`, `--move OLD:NEW…` (rename), `--postquery EXPR`,
`--sortasc [COL…]` / `--sortdesc [COL…]` (no names: every column, left to
right; give the file before them) / `--sort COL:a COL:d`,
`--round COL:N`, `--digits N`, `--cast COL:TYPE`, `--deduplicate [COL…]`,
`--dropna`, `--na_rep VAL`, `--removeheader`, and
`--meta KEY=VALUE` (provenance, see below).

Missing values in one column: `--dropna` drops rows with a gap in any column;
for one column filter instead, `--prequery 'a.notna()'` (before the command
runs) or `--postquery 'a.notna()'` (on the output). "2 or missing" is
`'b == 2 or b.isna()'`, or in SQL `b = 2 OR b IS NULL`: a comparison with a
missing value is false. Inequality differs: in a pandas expression `b != 3`
keeps the missing rows, in SQL `b <> 3` drops them. With `--backend duckdb`
only empty cells are missing; a column holding the text `NA` is read as text.

Output format: TSV unless `-o FILE` ends in `.json` (array of records),
`.jsonl`, `.md` (Markdown table) or `.tex` (bare booktabs tabular, for
`\input` in a LaTeX table); `--format tsv|json|jsonl|md|tex` does the same
on stdout. Lists and nested values are one line of JSON in TSV and stay
nested in JSON output. JSON read by `query` becomes a table, so JSON output
writes a key missing from a record as `null`: to filter JSON and keep it
JSON, use jq, not dftk.

## Choosing a command

Look at a table first:

| Need | Command |
|------|---------|
| Column names and numbers (for `cut -f` / awk `$N`), dtypes, null counts | `dftk info FILE` |
| Distributions and data-quality flags per column | `dftk describe FILE` |
| Show a parquet file as TSV | `dftk print FILE` |

Transform:

| Need | Command |
|------|---------|
| New column from a formula: `z = x / y`, `where(...)`, string, DNA and statistical functions | `eval -f`, `eval -c` (constant), `eval -s` (string) |
| Fill empty cells: from another column, a group mean, the row above (`ffill`, per group with `groupby`) or by interpolation; sort first, fills follow row order | `eval -f "x = x.fillna(y)"`, `"x = x.groupby(g).ffill()"` (see `eval -h`) |
| Filter rows (pandas expression) or run any DuckDB SQL (`FROM data`) | `query -q` / `query --sql` |
| Read JSON or JSON Lines (no input needed); flatten nested fields with `pos.*`, lists with `unnest()` | `query --sql "SELECT * EXCLUDE (pos), pos.* FROM 'f.jsonl'"` |
| Join two tables, including anti-joins; `--validate m:1` (or `1:1`, `1:m`) stops if keys repeat where they shouldn't (a warning names keys repeated in both files, whose rows multiply) | `merge DATAFILE -r OTHER -k KEY [-t left] [--only left] [--validate m:1]` |
| Stack tables row-wise; `--filelist` takes the file names from a file or stdin (one per line, or a column of a table with a header) instead of xargs | `concat A B C [--sourcecol src]` / `concat --filelist LIST [--filecol COL]` |
| Add one row (`-c COL=VALUE`; columns not given stay empty); without input, a one-row table, also as JSON (`--format json`) | `append [FILE] -c COL=VALUE … [--fill V] [--strict]` |
| Add a row to a status log file in place (created if missing, safe for parallel jobs; `.tsv`, `.jsonl` or `.parquet`) | `append log.tsv --inplace -c step=X -c status=ok --timestamp [--strict]` |
| Wide to long / long to wide plus aggregation (without `-f`: numbers averaged, text just moved, one value per cell; `-f first`/`last` when several) | `melt` / `pivot -i ROWS -g COLS -v VALS -f FUNCS` |
| Split comma-separated values in a cell into one row each, repeating the other columns | `explode -c COL [--sep SEP]` |
| Join a column's values within groups of rows into one cell (`GO:1,GO:2`), the inverse of explode | `implode -c COL [-i KEYS] [--unique] [--sortvalues]` |
| Swap rows and columns | `transpose` |
| Rename columns to lowercase identifiers (`Sample ID` → `sample_id`, `GC %` → `gc_pct`) so SQL, `eval` and formulas need no quoting | `cleannames [--mapping FILE]` |
| Per-group values broadcast to every row (group mean, rank, cumsum, quantile bin) | `func -c COL -t TRANSFORM -g GROUP` |
| Fill gaps on a straight line (or with the value before/after) within groups, by an x column for uneven spacing | `func -c COL -t interpolate -g GROUP --xcol X` (`-t ffill`, `-t bfill`) |
| Bin a numeric column | `binx -c COL -b 0:100:10` |
| Normalise, rank-transform or detrend columns | `scale` |
| Look up y at x from a reference curve | `interp DATAFILE --ref CURVE -x X -v Y` |
| Number rows (1, 2, 3, …, again in each group with `-g`), or number groups by first appearance; sort in an earlier step for another order | `func -t rownum [-g G]`, `func -t groupnum -g G` |
| Run-length segment IDs | `segid` | (a new number each time the value changes)
| Random sample, optionally per group | `sample -n N` / `sample -f FRAC [-g G]` |
| One output file per group | `split -g G --template 'out/{G}.tsv'` |
| Add a column of random variates | `randvar` |

Statistics (all accept `-g` for per-group results):

| Need | Command |
|------|---------|
| count, mean, std, median, CI, sem, skew … | `stat -c COL…` (`--bootstrap N` available) |
| Weighted versions | `wstat` |
| Linear, robust and weighted regression (R-style formula) | `fit -f "y ~ x + z"` |
| p-values for column pairs (t, Mann-Whitney, KS, …) | `test -c A:B -d p --test NAME` |
| Correlations with CIs, bootstrap, tail dependence | `corr -c A:B` (globs: `-c '*:*'` every pair once) |
| Correlation matrix, every pair both ways plus the diagonal | `corr --all [COL…]` |
| -log10(p) from chi-squared (exact where p underflows to 0), p ↔ chi-squared, t → p, SE from effect and p; arguments are columns or numbers, whole columns at once | `eval -f "mlogp = chi2_to_neglogp(Chisq, 1)"` (`neglogp_to_chi2`, `pval_to_chi2`, `t2pval`, `pval2se`) |

Plots (always with `-f FILE`): `scat` (scatter; `--fit` for an OLS line,
`--fit lowess` for a smooth curve, per group with `-g`; `--hexbin` for
tables too large for points; `--xerr SE --yerr SE` error bars, `--errscale 1.96`
for 95 % CIs; `--fit -w W --nointercept` weighted line through the origin, e.g.
an IVW Mendelian-randomisation slope with `W = 1/se_y**2` from `eval`), `line`, `hist`
(also KDE), `box` (box or `--kind violin` plot of `-y VALUE` by `-x CATEGORY`, `-g`
side by side, `--points` jittered on top, `--count` n per box), `bar` (one bar per row of
precomputed values, `-x CATEGORY -y VALUE`, `--yerr SE` or `--yci LO,HI`, `-g` side by side,
`--horizontal`, `--labels`; summarise first: `stat -g cat -c col -o | bar -x cat -y mean --yerr sem`), `chi` (tail-dependence chi-plot), `heatmap` (coloured grid from a
long table `-x COL -y COL -v VALUE`, or a wide one with `-y ROWS`; `--subgraphcol`
panels share rows, columns and one colour scale; a
correlogram is `corr --all -o | heatmap -x col1 -y col2 -v correlation
--annot --vmin -1 --vmax 1`), `pairs` (scatter-plot matrix with KDEs on the diagonal; `-c COL…`,
`-g COL`, `--upper corr`), `manhattan` (genome-wide -log10(p); columns
`Chr`, `pos`, `Pval` by default, `--chi2col COL` when p underflows to 0,
`--sig`/`--suggestive` lines, points with p > 0.01 thinned, `--logy` log
scale above 10, `--miami COL [UPPER LOWER]` two scans, the second upside
down below it, `--labelcol COL` labels variants with text in COL, once per
text and chromosome, the labelled variants on stdout, `--labelnumbers`), `qq` (QQ plot of p-values with a 95 % band and the genomic inflation
lambda; same p-value options, `-g` one curve and lambda per group, `--logy`),
`locus` (one region, cut out with `query` first: -log10(p) by position, `--ldcol r2`
colours by LD with the lead, `--lead`/`--label` take an ID or `chr6:32600000`),
`phewas` (-log10(p) per phenotype grouped by `category`, labels from `phenotype`;
`--betacol beta` triangles up/down by sign, Bonferroni line by default, hits labelled
and listed on stdout (`> labels.tsv`); `--labelpercat 1` one label per category,
`--labelnumbers` numbers, with them in that list as the key; categories equally wide unless `--catwidth count`;
`--subgraphcol MODEL` stacks one panel per burden model or gene, same x, one y axis,
Bonferroni per panel),
`forest` (estimates with intervals, one row each, file order top to bottom:
`-y LABEL -x EST --se SE` or `--ci LO,HI`; `--exp` for log odds ratios, `--text`
`--textcol Pval n` numbers on the right, `-g` series per row, `--section` headers;
`fit -o | forest -y marker -x effect --ci cilo,cihi` plots coefficients). `-g COL`
overlays groups, `--subgraphcol COL` makes panels. `scat`, `line`, `hist` take
`--vline X[:LABEL]` / `--hline Y[:LABEL]` reference lines (`forest` takes `--vline`, `box` `--hline`);
`scat`, `line` take `--abline A:B[:LABEL]` for y = A + B*x (bare: y = x; `--abline=-1:2` for a
negative intercept).

Other: `dataset NAME` loads a bundled example table, `annotate FILE.parquet`
reads and writes provenance metadata, `clean` removes leftover temp pipe
files, `skill install` installs this skill for Claude Code and Codex,
`completion install` sets up Tab completion in bash or zsh.

## Examples

```bash
# Inspect
dftk info results.tsv

# Filter, derive a column, summarise per group
dftk query results.tsv -q "qual >= 30" -o \
  | dftk eval -f "ratio = alt_count / depth" -o \
  | dftk stat -c ratio -g sample

# SQL when a pandas expression gets awkward
dftk query results.parquet --sql \
  "SELECT sample, COUNT(*) AS n, AVG(depth) AS mean_depth
   FROM data GROUP BY sample ORDER BY n DESC"

# Gap to the previous segment per chromosome (LAG; quote keyword columns)
dftk query segments.tsv --sql \
  'SELECT *, "Begin" - LAG("End") OVER (PARTITION BY Chr ORDER BY "Begin") AS gap
   FROM data ORDER BY Chr, "Begin"'

# Join with an annotation table, keeping unmatched rows
dftk merge results.tsv -r annotation.tsv -k gene -t left -o merged.parquet

# Per-group regression, then keep only the slope rows
dftk fit merged.parquet -f "expression ~ dose" -g gene \
  --postquery "marker == 'dose'"

# Scatter plot coloured by group
dftk scat merged.parquet -x dose -y expression -g batch -f dose.png
```

Try a pipeline on real data before writing it against your own files: the
bundled datasets (`dftk dataset --list` lists them; `tips`, `penguins`,
`iris`, `diamonds` are good defaults) work anywhere, e.g.
`dftk dataset penguins -o | dftk stat -c body_mass_g -g species sex`.

## Provenance metadata

Parquet output can carry key/value annotations that survive later steps:

```bash
dftk query raw.parquet -q "pass_qc" -o clean.parquet --meta step=qc --meta build=hg38
dftk annotate clean.parquet            # list all annotations
dftk annotate clean.parquet --get build
```

Annotations read from an input are written again on every parquet output;
`--meta` adds keys or overrides them. TSV output has no metadata.

`append -c` values: numbers and `true`/`false` are typed, `'"007"'` (quoted)
stays text, `note=` is empty. In a TSV log, existing rows are never changed;
a new column is added at the end (`--strict` refuses one, to catch typos).

## Make and Snakemake

For rules in workflows (named outputs, wildcards, logs, provenance, when to
pipe inside a rule and when to split it), read
[references/snakemake.md](references/snakemake.md).
