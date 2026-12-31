# dftk — DataFrame analysis and manipulation toolkit

`dftk` is a command-line toolkit for exploratory data analysis on TSV files.
Each subcommand reads tabular data, performs one operation, and writes TSV to
stdout, making it easy to chain commands in pipelines.

`dftk` was developed during computational genomics research as a fast,
composable alternative to writing one-off pandas scripts. It is designed
for analysts who live in the terminal and want a consistent, pipeable toolkit
for the full data analysis pipeline — from initial exploration through
statistical modelling and publication-quality figures.

**No data file handy?** Every example below uses `dftk dataset` to pull in a
small, real dataset, so you can copy-paste any of them and run them right
now. Run `dftk dataset --list` to browse everything available (dozens of
datasets from seaborn, statsmodels, and pydataset, plus `gwas`, a synthetic
association scan, and `phewas`, a synthetic phenome-wide scan, both made by dftk). `dftk dataset NAME` searches dftk, seaborn,
statsmodels and pydataset in that order and returns the first match, so
`--source` is optional — pass it only to disambiguate a name that exists in
more than one source, or to restrict the search.

**Cheatsheet:** two landscape pages with the commands, options, SQL idioms,
plots and pipeline recipes at a glance —
[dftk-cheatsheet.pdf](https://github.com/hemingur/dataframe-toolkit/blob/main/docs/cheatsheet/dftk-cheatsheet.pdf).
Every example on it is run against dftk when it is built
(`python docs/cheatsheet/make_cheatsheet.py`).

## Installation

```bash
uv tool install dataframe-toolkit
dftk --help
```

Or with `pip`:

```bash
pip install dataframe-toolkit
```

To install the latest `main` branch directly from GitHub:

```bash
uv tool install git+https://github.com/hemingur/dataframe-toolkit.git
```

To install from a local clone:

```bash
git clone https://github.com/hemingur/dataframe-toolkit.git
cd dataframe-toolkit
uv tool install .
```

### Skill for coding agents

dftk ships an agent skill: a short guide that coding agents such as Codex
and Claude Code load when a task involves dftk. It covers the piping
conventions, which command to use for what, and patterns for Snakemake and
Make. Install it with:

```bash
dftk skill install            # every agent found: ~/.claude and/or ~/.codex
dftk skill install --codex    # only one (--claude or --codex; creates the folder)
dftk skill install --dir DIR  # another agent's skills folder
```

It prints where it installed the skill. Run it again after upgrading dftk
so the skill matches the installed version; it replaces only the earlier
dftk skill. The source is in `src/dftk/skills/dftk/`.

### Tab completion

```bash
dftk completion install                # for your shell ($SHELL): bash or zsh
dftk completion install --shell zsh
```

Tab then completes commands, options, the values an option allows
(`--format`, `--fit`, `--catwidth`, …) and file names. The script is plain
shell generated from dftk's own parsers, so pressing Tab is instant.

- bash: installed to `~/.local/share/bash-completion/completions/dftk`, which
  bash-completion loads by itself (most Linux systems load it in `~/.bashrc`;
  on macOS, `brew install bash-completion@2`). Open a new shell.
- zsh: installed to `~/.zfunc/_dftk`. Add `fpath+=~/.zfunc` to `~/.zshrc`
  before `compinit` (with Oh My Zsh, before the line that sources
  `oh-my-zsh.sh`), then open a new shell; if it doesn't complete,
  `rm ~/.zcompdump*` once.

Run it again after upgrading dftk so new options complete; `dftk skill install`
also refreshes an installed completion script. `dftk completion print`
writes the script to stdout instead.

## Quick example

```bash
dftk dataset tips | dftk stat - -c tip total_bill -g day
```

Chain commands with a bare `-o` (write a temp parquet, print its path)
instead of piping TSV text: the next command sees the path on stdin and reads
that file. It's faster for large data, keeps column types exact, and is the
recommended pattern once a pipeline has more than one step:

```bash
dftk dataset tips -o \
  | dftk pivot -i day -v tip -f mean -o \
  | dftk print
```

## Subcommands

### Data transformation

| Command      | Description                                                                          |
|--------------|---------------------------------------------------------------------------------------|
| `eval`       | Add or modify columns: eval expressions, string/path functions, statistical ops      |
| `query`      | Filter rows with pandas query expressions or SQL (`--sql` via DuckDB)                |
| `merge`      | Join two tables on key columns (inner/left/right/outer)                              |
| `concat`     | Concatenate tables row-wise; file names as arguments or from a list (`--filelist`)    |
| `append`     | Add one row from `-c COL=VALUE`; `--inplace` adds it to a file, e.g. a status log    |
| `melt`       | Reshape wide-to-long (`pd.melt`)                                                     |
| `explode`    | Split separated values in a cell (`a,b`) into one row per value                      |
| `implode`    | Join a column's values within groups into one cell, the inverse of `explode`         |
| `pivot`      | Reshape long-to-wide with per-cell aggregation (text values without `-f`: moved as they are) |
| `func`       | Column transforms: cumsum, group mean/sum/min/max/count/median/std, rank, qcut:N; interpolate/ffill/bfill within groups by an x column; row numbers (`rownum`, per group with `-g`) and group numbers (`groupnum`) |
| `scale`      | Normalise: z-score, min-shift, sum/max/mean scaling, Blom rank, regression residuals |
| `interp`     | Interpolate values from a reference curve into a table (1-D lookup)                  |
| `binx`       | Assign bin indices to a column based on explicit or generated edges                  |
| `transpose`  | Flip rows and columns; original column names land in a new `--keycol` column         |
| `segid`      | Assign a segment ID that increments on each value change in a column                 |
| `cleannames` | Rename columns to lowercase identifiers (`Sample ID` → `sample_id`), e.g. for SQL    |

### Statistics

| Command    | Description                                                                                         |
|------------|-----------------------------------------------------------------------------------------------------|
| `stat`     | Descriptive statistics (count/mean/std/CI/SEM/skew/kurtosis) with grouping and bootstrap            |
| `wstat`    | Weighted descriptive statistics (wmean, wstd, weighted quantile CI)                                 |
| `fit`      | OLS/robust/weighted regression via R-style formulas; tidy table, `--summary`, `--anova`             |
| `test`     | P-values between column pairs: t-test, Mann-Whitney, Wilcoxon, KS, correlations, bootstrap; groups  |
| `corr`     | Pairwise column correlations (Pearson/Spearman/Kendall) with optional BCa bootstrap CI; globs (`-c '*:*'`) or a full matrix (`--all`) |
| `describe` | Quick column-level summary (dtype, n, n_unique, n_null, sample values)                              |
| `info`     | Per-column dtype, null counts, and memory usage; `--summary` for dataset-level totals               |
| `randvar`  | Sample from a distribution and append as a new column (norm, alpha, beta, …)                        |

### Plots

All plot commands write a PNG/PDF when `-f FILE` is given, or display
interactively otherwise. They support `--groupcol` for colour grouping,
`--subgraphcol` for subplot grids, and figure/font presets for
publication-quality output.

| Command | Description                                                                                                                                                                         |
|---------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `scat`  | Scatter plot; OLS/robust or LOWESS fit (`--fit lowess`, one per group with `-g`), hexagonal binning for large tables (`--hexbin`), bubble size (`--sizecol`), colour (`--colorcol`), error bars (`--xerr`/`--yerr`, `--errscale 1.96`), weighted fit (`--fit -w W`) |
| `line`  | Line plot; optional error bars (`--yerr`) or intervals (`--yci lo,hi`), `-ls none -m o` for points only, and fit overlay                                                                                               |
| `box` | Box or violin plot (`--kind violin`) of a value by category; `-g` boxes side by side, `--points` every point jittered on top, `--count` n under each category, `--order` |
| `bar` | Bar chart of values already computed, one bar per row (`dftk stat -g … -o \| dftk bar -x cat -y mean --yerr sem`); `--yerr`/`--yci` error bars, `-g` groups side by side, `--subgraphcol` panels, `--horizontal`, `--labels` values on the bars |
| `hist`  | Histogram or KDE (`--kde`); normalisation, cumulative mode, mean±σ annotation (`--stats`)                                                                                           |
| `chi`   | Corner-resolved chi-plot: whether tail dependence sits in the lower or upper corner                                                                                                 |
| `heatmap` | Coloured grid of values from a long (`-x -y -v`) or wide (`-y`) table; correlograms from `corr --all`, `--annot`, `--lower`; `--subgraphcol` panels on one colour scale |
| `pairs` | Scatter-plot matrix with KDEs (or histograms) on the diagonal; `-g` colours groups, `--upper corr` puts r in the upper triangle |
| `qq` | QQ plot of p-values: observed against expected -log10(p), confidence band, genomic inflation λ; `-g` one curve and λ per group |
| `forest` | Forest plot: one row per estimate with its interval (`--se` or `--ci lo,hi`), `--exp` for odds/hazard ratios on a log axis, `--text`/`--textcol` numbers on the right, `-g` several series per row, `--section` headers |
| `phewas` | PheWAS plot: -log10(p) of each phenotype grouped by category (one colour each), ▲/▼ by the sign of `--betacol`, Bonferroni line, hits labelled; `--subgraphcol` stacks one panel per model or gene |
| `locus` | Regional association plot: -log10(p) in one region coloured by r² with the lead variant (`--ldcol`), lead as a diamond, `--lead`/`--label` by ID or `chr:pos` |
| `manhattan` | Genome-wide -log10(p) by position (`Chr`, `pos`, `Pval`, or `--mlogpcol`/`--chi2col`); significance lines, thinning for millions of variants, `-g`/`--subgraphcol` for several scans, `--miami`, labels from `--labelcol` |

`scat`, `line` and `hist` draw dashed reference lines with `--vline X` and `--hline Y`, each labelled when written `X:LABEL` (`--vline 412:carriers`); `forest` takes `--vline` and `box` `--hline`. `scat` and `line` also draw sloped lines y = A + B*x with `--abline A:B[:LABEL]` (intercept, then slope, as in R; `--abline 0:0.15:15%`), across the whole panel without changing its limits; a bare `--abline` is the identity line y = x, and a negative intercept is written `--abline=-1:2`. On log axes the line is drawn as the curve it is. With `--subgraphcol` the same lines go on every panel.

### Utilities

| Command    | Description                                                              |
|------------|--------------------------------------------------------------------------|
| `dataset`  | Load a curated example dataset from dftk, seaborn, statsmodels, or pydataset |
| `sample`   | Random row sampling (with or without replacement, by count or fraction)   |
| `split`    | Split a dataframe into one file per group                                 |
| `annotate` | Read and write provenance metadata (genome, source, …) in parquet files  |
| `print`    | Read any dftk input (TSV, parquet, stdin) and write TSV, JSON, Markdown or LaTeX |
| `clean`    | Remove leftover temp parquet pipe files from interrupted pipelines       |
| `completion` | Tab completion for bash and zsh: `dftk completion install`            |
| `help`     | List all subcommands or show full help for one: `dftk help stat`       |

## Common patterns

### Chaining commands

```bash
# z-score sepal_length within species, then fit against petal_length
dftk dataset iris -o \
  | dftk scale -c sepal_length -g species -o \
  | dftk fit -f "sepal_length_scaled ~ petal_length" -g species
```

### Clean up spreadsheet headers

Headers such as `Country Name` or `1960` need quoting in SQL. `cleannames` turns them into lowercase identifiers (`country_name`, `x1960`) and keeps the original names in the parquet metadata (`dftk annotate FILE`):

```bash
dftk dataset fertility -o \
  | dftk cleannames -o \
  | dftk query --sql "SELECT country_name, x1960, x2000 FROM data LIMIT 3"
```

For your own export, `dftk cleannames data.tsv --backend duckdb -o data.parquet` also keeps integer columns with empty cells as integers.

### JSON files

DuckDB reads JSON itself, so `query --sql` takes a JSON file in `FROM` (a file of records, `[{...}, {...}]`, or JSON Lines, one object per line; `'logs/*.jsonl'` reads several). When the SQL doesn't use the `data` table, dftk reads no input. In TSV a nested object or list is shown as one line of JSON (`["x","y"]`), which later commands can't compute on, so flatten it in the same query: `pos.*` makes a column of each field, `len()` counts a list and `unnest()` gives one row per item:

```bash
printf '%s\n' '{"id": 1, "pos": {"chr": "1", "start": 100}, "tags": ["x", "y"]}' \
              '{"id": 2, "pos": {"chr": "2", "start": 200}, "tags": []}' \
  > records.jsonl
dftk query --sql \
  "SELECT * EXCLUDE (pos, tags), pos.*, len(tags) AS ntags FROM 'records.jsonl'"
# id  chr  start  ntags
# 1   1    100    2
# 2   2    200    0
dftk query --sql "SELECT id, unnest(tags) AS tag FROM 'records.jsonl'" -o \
  | dftk pivot -i tag -v id -f count
```

A field that is a string in some records and a list in others (a variant catalog's `ReferenceRegion`, say) gets DuckDB type JSON; TSV shows its strings without quotes and its lists as JSON. `json_type()` tells them apart, so a list can become one row per item:

```bash
printf '%s\n' '{"locus": "AFF2", "region": "chrX:1-60"}' \
              '{"locus": "ATXN7", "region": ["chr3:1-30", "chr3:30-42"]}' \
  > catalog.jsonl
dftk query --sql "
  SELECT locus,
         unnest(CASE WHEN json_type(region) = 'ARRAY' THEN region->>'\$[*]'
                     ELSE [region->>'\$'] END) AS region
  FROM 'catalog.jsonl'"
# locus  region
# AFF2   chrX:1-60
# ATXN7  chr3:1-30
# ATXN7  chr3:30-42
```

dftk reads JSON as a table, and a table has every column in every row: a record without a key gets an empty cell, and JSON output (`-o FILE.json`, `.jsonl`, `--format json`; see [Output formats](#output-formats)) writes that cell as `null`. So dftk is the tool for getting a table out of JSON, not for filtering JSON and keeping it JSON. With a third record `{"locus": "ATXN8"}` in `catalog.jsonl`:

```bash
dftk query --sql "SELECT * FROM 'catalog.jsonl' WHERE locus LIKE 'ATXN%'" --format jsonl
# {"locus": "ATXN7", "region": ["chr3:1-30", "chr3:30-42"]}
# {"locus": "ATXN8", "region": null}
```

[jq](https://jqlang.org/) filters records without making a table, so each comes out as it went in, and can also write TSV for a dftk pipeline:

```bash
jq -c 'select(.locus | startswith("ATXN"))' catalog.jsonl
# {"locus":"ATXN7","region":["chr3:1-30","chr3:30-42"]}
# {"locus":"ATXN8"}
jq -r '[.locus, (.region // "" | tostring)] | @tsv' catalog.jsonl
# AFF2   chrX:1-60
# ATXN7  ["chr3:1-30","chr3:30-42"]
# ATXN8
```

JSON output is for tables: results, small records (`append`, below), input for tools that want JSON. Nested values and mixed fields are written as JSON again.

### One row: status logs and small records

`append` adds one row from `-c COL=VALUE` values; columns not given stay empty. Numbers and `true`/`false` are typed, a quoted value (`'"007"'`) stays text and `note=` is empty. Without input it makes a one-row table, a quick way to write a small JSON record:

```bash
dftk append -c sample=S12 -c reads=48213 -c ok=true --format json
# [
#   {"sample": "S12", "reads": 48213, "ok": true}
# ]
```

`--inplace` adds the row to a file, creating it if missing: a status log that parallel jobs (Snakemake rules, array jobs) can write to, since the file's directory is locked while each row is written. `--timestamp` adds the local time as ISO 8601 text (`2026-11-09T19:13:57`, no space, so `awk` and `cut` see one field; a real timestamp in `.parquet`), and `--strict` refuses columns the log doesn't have, so a typo can't start a new one:

```bash
dftk append runs.tsv --inplace -c step=align -c sample=S12 -c status=ok --timestamp
dftk append runs.jsonl --inplace -c step=align -c reads=48213 --timestamp
```

A row whose columns are all in a TSV header, and any `.jsonl` row, is written as one more line; existing rows are never changed. A new column, or a `.parquet` log, rewrites the file (to a temp file that then replaces it). In a `.jsonl` log records need not share keys; read it back with `dftk query --sql "SELECT * FROM 'runs.jsonl'"`.

### Large tables: hexbin instead of points

With tens of thousands of points a scatter plot is a solid blob. `--hexbin` counts points per hexagon instead (`--hexlog` for a log colour scale), and `--fit lowess` adds a smooth curve:

```bash
dftk dataset diamonds -o \
  | dftk scat -x carat -y price --hexbin --hexlog --logx --logy -f diamonds.png
```

`--colorcol COL` colours each hexagon by the mean of `COL` instead of the count; with `--subgraphcol` all panels share one colour scale.

### Group summary then plot

```bash
dftk dataset tips -o \
  | dftk stat -c tip -g day -o \
  | dftk line -x day -y mean --yerr sem -f fig.png
```

### Wide-to-long then plot overlaid histograms

```bash
dftk dataset iris \
  | dftk melt - -i species -d measurement -v value \
  | dftk hist - -x value -g measurement -k -f dist.png
```

### Interpolation (standard curve lookup)

```bash
printf "conc\tfluor\n0\t5\n10\t52\n20\t98\n30\t151\n" > stdcurve.tsv
printf "sample\tfluor\ns1\t60\ns2\t110\n" \
  | dftk interp - --ref stdcurve.tsv -x fluor --refx fluor -v conc -d conc_ng_ul
```

### Filling missing values

`eval -f` takes pandas column methods (`COL.method(...)`); `fillna`,
`ffill`, `bfill` and `interpolate` fill empty cells and keep the others.

| Formula | Fills with |
|---|---|
| `x = x.fillna(y)` | the value in column `y` |
| `x = x.fillna(0)`, `sex = sex.fillna('unknown')` | a fixed value |
| `x = x.fillna(y).fillna(0)` | `y` first, then 0 |
| `x = x.fillna(x.groupby(g).transform('mean'))` | the mean of the row's group (or `'median'`, ...) |
| `x = x.ffill()` / `x = x.bfill()` | the value above / below (`ffill(limit=1)`: at most one row) |
| `x = x.groupby(g).ffill()` | the value above, within each group of `g` |
| `x = x.interpolate()` | a straight line between the values above and below, by row position |

Write to a new column (`x_filled = x.fillna(y)`) to keep the original, and
mark the gaps first (`missing = x.isna()`) to tell filled values apart.
Only empty cells are filled: a missing row (a year with no row at all) is
not added.

**Defaults from another table.** A column that is in both files gets the
suffix `_r` from `merge`; fill from it, then drop it. Here the defaults are
each species' median body mass:

```bash
dftk dataset penguins -o | dftk pivot -i species -v body_mass_g \
  -f median --move median_body_mass_g:body_mass_g -o defaults.parquet
dftk dataset penguins -o \
  | dftk merge -r defaults.parquet -k species -t left -o \
  | dftk eval -f "body_mass_g = body_mass_g.fillna(body_mass_g_r)" \
      --drop body_mass_g_r
```

**From neighbouring rows** (`co2` is a weekly series with gaps):

```bash
dftk dataset co2 -o | dftk eval -f "ffill = co2.ffill()" \
  -f "bfill = co2.bfill()" -f "linear = co2.interpolate()"
```

`ffill` leaves the first rows empty and `bfill` the last ones;
`x.ffill().fillna(x.bfill())` fills both. `interpolate()` counts one step
per row, so the rows must be evenly spaced; for unevenly spaced rows use
`func -t interpolate --xcol X` (below), and for a lookup from a reference
curve, `dftk interp`.

**Row order and groups.** These methods use the rows in the order they are
in. Sort first, in a step of its own: `--sortasc` applies to a command's
output, so in the same command it would come after the fill. When a table
holds several series (sites, countries, samples), fill within each group,
or values are taken from the neighbouring group. Rows of a group don't need
to be next to each other, but within each group they must be in order:

```bash
dftk dataset healthexp -o \
  | dftk eval -f "le = Life_Expectancy.where(Year % 10 != 5)" \
      --sortasc Country Year -o \
  | dftk eval -f "le_filled = le.groupby(Country).ffill()"
```

For interpolation within groups, `func -t interpolate` does it in one
step. It draws the line against an x column (`--xcol`, required), so
unevenly spaced rows (missing years, genome positions) get the right
values; it takes each group's rows in X order itself, so no sort step is
needed, and it leaves gaps before a group's first value or after its last
empty. `-t ffill` and `-t bfill` work the same way; chained after
`interpolate` on the same column (`-d`), they fill those ends too:

```bash
dftk dataset healthexp -o \
  | dftk eval -f "le = Life_Expectancy.where(Year % 10 != 5)" -o \
  | dftk func -c le -t interpolate -g Country --xcol Year -d le_filled -o \
  | dftk func -c le_filled -t ffill -g Country --xcol Year -d le_filled -o \
  | dftk func -c le_filled -t bfill -g Country --xcol Year -d le_filled
```

`eval`'s `interpolate()` counts one step per row: with 10 at x=2 and 14 at
x=6, it gives the gap at x=5 12.0, where `func --xcol` gives 13.0.

### Differences between rows

For the change in a column from one row to the next, `eval -f` takes
pandas `diff()` and `pct_change()`, also within groups. They use the rows
in their order, so sort first, in a step of its own:

```bash
dftk dataset healthexp -o | dftk eval --sortasc Country Year -o \
  | dftk eval -f "change = Spending_USD.groupby(Country).diff().round(1)" \
      -f "pct = (Spending_USD.groupby(Country).pct_change() * 100).round(1)" \
      -f "years = Year.groupby(Country).diff()"
```

```text
Year  Country  Spending_USD  Life_Expectancy  change  pct   years
1971  Canada   313.391       72.8
1976  Canada   543.337       73.8             229.9   73.4  5.0
1979  Canada   692.269       75.1             148.9   27.4  3.0
1980  Canada   791.812       75.2             99.5    14.4  1.0
```

The first row of each country gets an empty cell. Without
`groupby(Country)`, it would be compared with the last row of the
previous country.

To compare a value with one in another column of the previous or next row, for example the
gap between segments given by `Chr`, `Begin`, `End`, use SQL's `LAG()` /
`LEAD()` in `query --sql`:

```bash
dftk query segments.tsv --sql \
  'SELECT *, "Begin" - LAG("End") OVER (PARTITION BY Chr ORDER BY "Begin")
     AS gap
   FROM data ORDER BY Chr, "Begin"'
```

```text
Chr   Begin  End  Id  gap
chr1  100    200  a
chr1  250    400  b   50
chr1  390    500  c   -10
chr2  50     80   d
chr2  100    300  e   20
```

A negative gap is an overlap, and the first segment on each chromosome
gets an empty cell. `lead("Begin") OVER (...) - "End"` gives the gap to
the next segment instead.

- `Begin` and `End` are SQL keywords: quote such column names with double
  quotes and the whole statement with single quotes.
- No sorting is needed first; `ORDER BY` inside `OVER` sets the order.
- Integers stay integers.

`eval -f` can do the same with pandas `shift`, but it goes by row order, so
sort by `Chr` and `Begin` first (results are floats):

```bash
dftk eval segments.tsv -f 'gap = Begin - End.groupby(Chr).shift()'
```

Without `groupby(Chr)` the first segment of a chromosome is compared with
the last one of the previous chromosome.

### Correlograms and heatmaps

`corr --all` correlates every pair of numeric columns both ways round, plus the diagonal, which is the square table `heatmap` draws. Values of both signs get diverging colours centred on 0; `--vmin -1 --vmax 1` keeps the full scale for r, so a weak correlation doesn't look strong. `--annot` writes the values in the cells and `--lower` keeps the lower triangle:

```bash
dftk dataset iris -o | dftk corr --all -o \
  | dftk heatmap -x col1 -y col2 -v correlation --annot --vmin -1 --vmax 1 -f iris_corr.png
dftk dataset diamonds -o | dftk corr --all --method spearman -o \
  | dftk heatmap -x col1 -y col2 -v correlation --annot --lower --square \
      --vmin -1 --vmax 1 -f diamonds_corr.png
```

Missing values are dropped pair by pair, so `nobs` can differ between cells; `dftk print --dropna -o | dftk corr --all` uses the complete rows throughout. p-values are not adjusted for multiple testing.

For the shape of each relationship, not just r, `pairs` draws every pair of columns as a scatter plot with each column's KDE on the diagonal; `-g` colours groups (each group's KDE scaled by its share of the rows) and `--upper corr` writes r in the upper triangle, with `-g` also r within each group, which can differ even in sign from r over all rows:

```bash
dftk dataset iris -o | dftk pairs -g species -f iris_pairs.png
dftk dataset iris -o | dftk pairs -g species --upper corr --diag hist -f iris_pairs_r.png
```

`heatmap` draws any table with one row per cell (`-x -y -v`), or a wide one with `-y` naming the row labels and the other numeric columns as heatmap columns, as `pivot` makes it:

```bash
dftk dataset penguins -o | dftk pivot -i species -g island -v body_mass_g -f count -o \
  | dftk heatmap -y species --annot --cmap Blues -f penguin_counts.png
```

`--subgraphcol` draws one heatmap per value of a column, side by side. Every panel has the same rows, columns and colour scale, with one colour bar, so a colour means the same value in every panel:

```bash
dftk dataset penguins -o | dftk pivot -i species island sex -v body_mass_g -f mean -o \
  | dftk heatmap -x island -y species -v mean_body_mass_g --subgraphcol sex \
      --annot --fmt .0f -f penguin_mass_by_sex.png
```

### Manhattan plots

`manhattan` draws -log10(p) of every variant along the genome, chromosomes end to end in order (1–22, X, Y, MT; a `chr` prefix is ignored). The columns are `Chr`, `pos` and `Pval` unless named with `--chrcol`, `--poscol` and `--pcol`; a missing default is looked for under common spellings (`CHR`, `#CHROM`, `BP`, `P`, …). `dataset gwas` is a synthetic scan to try it on:

```bash
dftk dataset gwas -o | dftk manhattan -f manhattan.png
dftk dataset gwas -o | dftk manhattan --ylim 0 40 --sig 1e-6 --suggestive none -f manhattan.png
```

A p-value below about 1e-308 is stored as 0, which plots as -log10(p) = 323 with a warning. A chi-squared column gives the true value however small p is (`--chi2df`, default 1, a number or a column), and `--mlogpcol` takes a column that already holds -log10(p), such as regenie's `LOG10P`:

```bash
dftk dataset gwas -o | dftk manhattan --chi2col Chisq -f manhattan.png
```

Points with p > 0.01 are thinned to one per cell of a grid finer than the figure (`--no-thin` draws all), and points are rasterized: ten million variants take a few seconds and a PDF stays small. `--ylim LO HI` caps the axis, with points above it drawn as triangles on the top edge. `--logy` instead keeps every peak: the axis is linear up to -log10(p) = 10 and logarithmic above it (`--logy 5` moves the switch), so a peak at 380 and one at 8 both show. `--sigcolor red` colours the points past the `--sig` line.

Several scans in one table: `--subgraphcol study` draws a panel each, `-g study` a colour each, and `--miami study` draws two of them face to face (a Miami plot): the first on top, the second upside down below it, with the chromosome numbers between them. The column must hold two values, or name the two to draw (`--miami study a b`, top first). Here the second scan is the example one with every chi-squared halved:

```bash
dftk dataset gwas -o \
    | dftk eval -f "half = Chisq / 2" --select Chr pos Chisq half -o \
    | dftk melt -i Chr pos -d study -v chi2 -o \
    | dftk manhattan --chi2col chi2 --miami study --sigcolor red -f miami.png
```

`--labelcol COL` labels the variants that have text in that column (empty or missing: no label). Make the column with `eval` or `merge`, e.g. the SNP name of the strongest variant of each chromosome with a hit. A text is drawn once per chromosome and scan, at its strongest variant, so a gene name on every variant of a gene gives one label. Labels too long for the room on the right go to the left of their point. The labelled variants are written to stdout as TSV, and `--labelnumbers` draws numbers instead of the text, with the numbers in that table as the key for a caption:

```bash
dftk dataset gwas -o | dftk func -t rank -c Pval -g Chr -o \
    | dftk eval -f 'lbl = where((Pval_rank == 1) & (Pval < 5e-8), SNP, "")' -o \
    | dftk manhattan --labelcol lbl -f manhattan.png > labels.tsv
```

`qq` plots the same p-values (same column options, no chromosome or position needed) against what null tests would give, with a 95 % band (`--ci`) and the genomic inflation factor λ, the median chi-squared over its null median. A curve lifted off the diagonal from the start, λ above about 1.05, points to stratification or other inflation; a few points leaving it at the top are associations. With `-g`, each group gets its own curve and λ:

```bash
dftk dataset gwas -o | dftk qq -f qq.png
dftk dataset gwas -o | dftk eval -f "Chisq = Chisq * 1.15" -o | dftk qq --chi2col Chisq -f qq.png
```

`qq --logy` makes its y axis linear up to 10 and logarithmic above, as in `manhattan`.

`locus` zooms in on one region: -log10(p) against position in Mb, the points coloured by r² with the lead variant (`--ldcol`, five bins, grey where missing) and the lead drawn as a diamond. It plots the rows it gets, so cut the region out with `query` first (input on several chromosomes is an error that suggests a query around the top hit). The lead is the smallest p-value unless `--lead` names one, and `--label` names more variants to write on the plot; both take an ID (`SNP` column, or `--idcol`) or a position like `chr6:32600000`. dftk doesn't compute LD: merge in r² with the lead, e.g. from `plink --r2 --ld-snp`. `dataset gwas` has an `r2` column around each peak:

```bash
dftk dataset gwas -o | dftk query -q "Chr == '6' and pos > 31.6e6 and pos < 33.6e6" -o \
    | dftk locus --ldcol r2 -f locus.png
```

`phewas` draws a phenome-wide scan: -log10(p) of each phenotype, the phenotypes grouped by category along the x axis in one colour per category (columns `category`, `phenotype` and `Pval` unless named with `-c`, `-l` and the p-value options of `manhattan`). With `--betacol beta` the points are triangles pointing up or down with the sign of the effect. The significance line is Bonferroni (0.05 / number of tests) unless `--sig` gives a p-value, and the phenotypes above it are labelled, at most `--label N` (default 10). `--labelpercat 1` labels only the strongest hit of each category. The labelled phenotypes are written to stdout as TSV, and `--labelnumbers` writes numbers instead of names, left to right, and adds them to that table as the key for a caption. Every category is as wide on the x axis (`--catwidth count` makes a category as wide as its number of phenotypes). One row per phenotype: pick one genotype or mask with `query` first, or draw one panel each with `--subgraphcol`.

```bash
dftk dataset phewas -o | dftk query -q "genotype == 'het'" -o | dftk phewas --betacol beta -f phewas.png
dftk dataset phewas -o | dftk query -q "genotype == 'het'" -o \
    | dftk phewas --betacol beta --labelpercat 1 --labelnumbers -f phewas.png > phewas_key.tsv
```

`--subgraphcol COL` stacks one PheWAS per value of a column: burden models of one gene, genes within one model, or genotypes. A phenotype stands at the same x in every panel and the panels share one y axis. The Bonferroni line counts each panel's own tests; `--sig P` draws one line at P in all of them:

```bash
dftk dataset phewas -o | dftk phewas --betacol beta --subgraphcol genotype -f phewas_by_genotype.png
```

`forest` draws one row per estimate: a point with its interval, labels down the left, top to bottom in file order (sort first to order them), and a reference line at 0. Give the interval as two columns (`--ci lo,hi`) or a standard error (`--se se`, ± 1.96 SE, `--level` to change). `--exp` turns log odds ratios (or any log-scale estimate) into ratios on a log axis with the reference at 1; `--text` writes `estimate [lo, hi]` to the right and `--textcol` adds columns such as the p-value or the number of carriers. `-g` puts several series on each row (het and hom carriers, two cohorts), `--section` groups rows under bold headers, `--weighted` sizes the markers by 1/SE². Coefficients from `fit`:

`dataset phewas` is a simulated phenome-wide scan of loss-of-function carriers (heterozygous and homozygous rows per phenotype, log odds ratios, five real effects) to try it on:

```bash
dftk dataset phewas -o | dftk query -q "genotype == 'het' and Pval < 0.01" --sortasc Pval -o \
    | dftk forest -y phenotype -x beta --se se --exp --text --textcol Pval -xl "odds ratio" -f top.png
```

```bash
dftk dataset tips -o \
    | dftk fit -f "tip ~ total_bill + size + C(day) + C(smoker)" --postquery "marker != 'Intercept'" -o \
    | dftk forest -y marker -x effect --ci cilo,cihi --text -f coef.png
```

### Bootstrap confidence intervals

Bootstrap mode repeats the full stat computation N times on resampled data
and emits one row per resample (tagged with `samplenum`) — pipe into `pivot`
with percentile aggfuncs (`cilo`/`cihi`) to collapse that into an empirical
confidence interval:

```bash
dftk dataset tips -o \
  | dftk stat -c tip -g day --bootstrap 1000 --randomseed 42 -o \
  | dftk pivot -i day -v mean -f mean cilo cihi -o \
  | dftk print
```

## Input/output

All commands accept:

- A TSV filename as a positional argument
- A `.parquet` filename to read a named parquet file directly
- Nothing, or `-`, to read stdin: either TSV, or the parquet path printed by
  a previous command's bare `-o` (that temp file is then read and deleted)
- A pipe as the filename, e.g. `<(grep -v '^#' data.tsv)` or `<(dftk … -o)`,
  read the same way as stdin
- JSON through `query --sql "SELECT … FROM 'f.jsonl'"`, which needs no
  other input (see [JSON files](#json-files))

```bash
dftk dataset tips -o | dftk stat -c tip -g day        # parquet path on stdin
dftk dataset tips | dftk stat -c tip -g day           # TSV on stdin
dftk merge -l tips.tsv -r <(dftk pivot tips.tsv -i day -v tip -f mean -o) -k day
```

Older scripts give `...` as the file to read a parquet path from stdin; that
still works. In zsh with Oh My Zsh an unquoted `...` becomes `../..`, so
leave it out (or use `-`) in scripts you share.

### Output formats

Without `-o`, output is TSV on stdout. `-o` alone, or `-o FILE.parquet`, writes parquet and prints the path for the next command; `-o FILE` writes TSV, except for these extensions:

| `-o` | Writes |
|------|--------|
| `FILE.json` | JSON array of records |
| `FILE.jsonl` | JSON Lines, one record per line |
| `FILE.md` | Markdown table (numeric columns right-aligned) |
| `FILE.tex` | bare LaTeX `tabular` with booktabs rules |

`--format tsv|json|jsonl|md|tex` writes the same formats to stdout, or overrides the extension. `--digits N` applies to all of them. The `.tex` file is only the tabular, with special characters (`_ & % $ # { } ~ ^ \ | < >`) escaped; it needs `\usepackage{booktabs}`, and goes inside your own `table` environment with `\input{tips_by_day.tex}`. Add `\usepackage[T1]{fontenc}` (pdfLaTeX's default font has no straight `"`, which JSON lists contain):

```bash
dftk dataset tips -o | dftk pivot -i day -v tip -f mean count --digits 3 --format md
# | day | mean_tip | count_tip |
# | --- | ---: | ---: |
# | Thur | 2.77 | 62 |
# ...
dftk dataset tips -o | dftk pivot -i day -v tip -f mean count --digits 3 -o tips_by_day.tex
```

### Comment lines and preambles

dftk has no comment or skip-rows option: `#` is ordinary data, so headers
like `Count #` and values like `A #1` are read as they are. Drop comment
lines or a preamble in the shell instead:

```bash
grep -v '^#' data.tsv | dftk print           # drop every line starting with #
tail -n +3 data.tsv | dftk print             # skip a 2-line preamble
dftk print <(grep -v '^#' data.tsv)          # the same, as a filename
```

With `--backend duckdb`, a whole-line `#` comment below the header is an
error, and `#` lines above the header are skipped.

### Files without a header

`--noheader` reads the first line as data and names the columns `V1`,
`V2`, …. It only describes the input: the output gets a header (`V1 V2 …`)
unless you add `--removeheader`. Name the columns with `--move`:

```bash
dftk print data.txt --noheader --move V1:chr V2:begin V3:end -o named.tsv
dftk eval data.txt --noheader -f "len = V3 - V2" --removeheader   # no header out
```

In `merge`, `--noheader` applies to both files, so both sides are named
`V1 V2 …`. The key appears once and the right side's other columns get the
`_r` suffix. `--move` runs after the merge, so it renames the merged names:

```bash
dftk merge -l left.txt -r right.txt -k V1 --noheader
# V1  V2  V3  V2_r  V3_r
dftk merge -l left.txt -r right.txt -k V1 --noheader \
  --move V1:id V2:n V3:s V2_r:n2 V3_r:s2
# id  n  s  n2  s2
```

Parquet always has column names, so `--removeheader` with `-o` and
`--noheader` on parquet input do nothing (dftk warns).

Standard output options (available on all tabular commands):

- `-o` / `--output` — controls where output goes; takes an *optional* value:
  - `-o` alone — write a temp parquet to pipe into the next command, printing its path to stdout (auto-deleted once read)
  - `-o FILE.parquet` — write a named, reusable parquet, printing its path to stdout
  - `-o FILE` (no `.parquet` extension) — write TSV to `FILE`, with no stdout output
  - omit `-o` entirely — write TSV to stdout (the default)
- `--select col1 col2 …` — keep only these columns, in this order (globs allowed; a trailing `+` keeps the rest; a single `FIRST:LAST` selects by position). A name that is not a column is an error
- `--drop col1 col2 …` — remove these columns
- `--round N` — round numeric output
- `--postquery EXPR` — filter output rows after processing
- `--move OLD:NEW …` — rename columns
- `--removeheader` — leave out the header row in TSV output
- `--meta KEY=VALUE` — embed provenance metadata in parquet output (repeatable)

### Provenance annotations

Metadata embedded with `--meta` is stored in the parquet file schema and propagates
automatically through the pipe: every subsequent `-o` write re-embeds it alongside
any new `--meta` values.

```bash
# Tag a file at creation
dftk dataset iris -o iris.parquet --meta source=seaborn --meta species_col=species

# Inspect annotations
dftk annotate iris.parquet
# source        seaborn
# species_col   species

# Add or update an annotation in-place
dftk annotate iris.parquet --set step=raw

# Annotations survive piping
dftk eval iris.parquet -f "petal_area = petal_length * petal_width" -o iris2.parquet
dftk annotate iris2.parquet   # source, species_col, and step all still present
```

## Figure options (plot commands)

```text
--size single|double|full|WxH    size of the whole figure, panels included (single ≈ 3.5",
                                 double ≈ 7.2"); without it, each panel gets a default size
                                 and the figure grows with them up to 16x10
--fontsize screen|publication|presentation
-f FILE                          save to file (PNG/PDF/SVG); omit to display
--groupcol COL                   colour-code by this column
--subgraphcol COL                split into subplot grid by this column
--ncols N                        columns in subplot grid (default: auto)
--legend TEXT                    legend label for ungrouped series
```

## Dependencies

- `pandas`, `numpy`, `scipy` — core data handling and statistics
- `statsmodels` — regression (`fit`, `scale --resid`, `wstat`)
- `duckdb` — SQL queries (`query --sql`)
- `matplotlib`, `seaborn` — plots
- `pyarrow` — parquet I/O backend
