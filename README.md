# CM1-analysis

An analysis and plotting pipeline for output from the
[CM1 cloud model](https://www2.mmm.ucar.edu/people/bryan/cm1/), developed for
idealized derecho simulations.

The goal is one tool that takes any CM1 output file and produces a complete,
consistent set of analysis figures:

| Category | Contents |
|---|---|
| `planar` | Plan views at a level or the surface, wind and reflectivity swaths, run comparisons |
| `timeseries` | Domain-reduced quantities through a run, one line per run in an experiment |
| `statistics` | Distributions, effect sizes and correlations across experiments |
| `cross_section` | Vertical sections through the storm |
| `pressure` | Vertical momentum forcing: dynamic pressure-gradient force and effective buoyancy |
| `wind` | Helmholtz partition of the horizontal wind (rotational, divergent, harmonic) |
| `trailing` | Convection behind the line: its share of the wind swath, its intensity and its effect on the cold pool |
| `mechanism` | Each step from updraft to surface wind, per metre of line, compared across experiments |

> **Status:** the first six categories are ported from the original analysis
> scripts, and all are tested; `cm1plot list` shows every plot, the fields it needs
> and its options.

## Installation

Requires Python 3.12 or later. Use the conda environment, which pins
versions the tests pass with:

```bash
git clone git@github.com:admoorewx/CM1-analysis.git
cd CM1-analysis
conda env create -f environment.yml
conda activate cm1analysis
```

## Usage

```bash
# Grid, fields, and which plots this file supports
cm1plot inventory /path/to/cm1out_000120.nc

# All registered plots, the fields they need, and their options
cm1plot list --category planar

# Every planar plot for one run (a directory of cm1out_*.nc, or specific files)
cm1plot run planar /path/to/control -o images/

# A few plots at chosen times, quickly
cm1plot run planar /path/to/control -o images/ --plots cref,overview --times 7200,14400 --dpi 100

# An experiment group from the config: each run's plots plus comparisons with the reference run
cm1plot run planar -c config/local/derecho.yaml -e lapse_rate

# Storm-following west-east cross sections for one run
cm1plot run cross_section /path/to/control -o images/

# Domain-reduced timeseries (figures plus CSV of the values); with -e, one line per run
cm1plot run timeseries -c config/local/derecho.yaml -e lapse_rate

# Swath and cold-pool distributions and effect sizes against the reference run
cm1plot run statistics -c config/local/derecho.yaml -e lapse_rate --scope experiment

# Pressure (DVPGF / effective buoyancy) and wind (Helmholtz) decompositions
cm1plot run pressure /path/to/control -c config/local/derecho.yaml --times 7200
cm1plot run wind /path/to/control -o images/
```

Cross sections cut west-east along one fixed row, `y_km` (the middle of the
domain if unset), at every time and in every run; the `pressure` sections use
the same row unless `plots.pressure.y_km` sets their own. Along that row the
window follows the gust front, with most of it behind the front, and each
section is averaged over 40 km across the line. Storm-relative winds use the
system speed c_x, a line fit to the leading edge's position over an hour.
`auto_row: apex` or `max_wind` moves the row with the storm instead, and
`window_km`, `trailing_fraction`, `average_km` and `storm_u` in the config
override the rest; see `cm1analysis/sections.py`. The momentum-transport plot
(`cmt_section`) follows Mahoney et al. (2009, MWR 137, 3316).

The timeseries `section_fluxes` and `section_cooling` (and, with `-e`,
`compare_section_fluxes` and `compare_section_cooling`, one line per run)
average over the same slice the cross sections draw: the placed window, the
`average_km` band across the line and 0 to `top_km`, taken from the
`cross_section` settings and weighted by layer thickness. Hydrometeor mass
flux rho q w is split into upward (solid) and downward (dashed) parts. Each
part is summed over the slice and divided by every point in it, so the two
add up to the net mean flux. Cooling is minus the mean of each `cbud*` term,
in K/h. Each figure has the total first, then a panel per species or term, and
writes its values to a CSV. The individual series (`flux_up_qr`,
`flux_down_total`, `cooling_cbudevp`, `cooling_total`, ...) can also be listed
under `metrics`.

The `pressure` and `wind` decompositions solve elliptic problems per output
time. Each plot computes its decomposition once and caches it as netCDF
under `<output>/<run>/<category>/derived/`; later runs reuse a cached file
when the stored compute options match (set `recompute: true` to force a new
solve). Because there is one derived file per time, HPC jobs can split a run
with `--times`. The pressure solve is expensive at full resolution: restrict
it with `roi_km` and turn off the diagnostic tests (`sensitivity: []`,
`crop_test: false`, `frame_test: false`) for production runs. The wind
partition can also be run on its own with `python -m cm1analysis.wind`.

### Trailing convection

`trailing` separates convection behind the line from the line itself, by
distance from the gust front, and reports what it adds to the wind swath.
CM1's swath `sws` is sampled every model step, so where it rises between two
outputs the new peak happened in that interval and is credited to the region
the point was in. `trailing_swath` maps the swath with and without the peaks
set by trailing convection, `trailing_wind_area` shows strong-wind area by
region through time, `trailing_intensity` compares updraft cores with the
line's, and `trailing_regions` draws the regions so the definitions can be
checked. The `trailing_swath` CSV repeats the attribution for other values of
`trailing_km` and `near_km`. Peaks set before the first file cannot be
attributed, so pass the whole run where possible. The swath "without" trailing
convection is bookkeeping on one simulation, not a sensitivity experiment. See
`cm1analysis/trailing.py`.

Three more plots look at the cold pool (`cm1analysis/trailing_coldpool.py`).
`trailing_cooling` integrates the `cbud*` cooling over each region.
`trailing_arrival` composites the cold pool where trailing convection arrives,
against matched points it never came near. `trailing_parcels` follows air
forward from trailing convection, and backward from just behind the gust
front. It does this for periods of `follow_s`, one every `every_s` and the last
ending with the run, with one figure and CSV per period named by its start.
Periods that begin without trailing convection are left out.

Nothing is trailing until the gust front spans `min_line_km` north to south, so
the scattered cells before the line forms are not counted. For a full
simulation, look through the `trailing_regions` figures first: every number
depends on the regions being right at all stages of the storm.

```bash
cm1plot check trailing /path/to/control      # every file readable, times in order, fields present
cm1plot run trailing /path/to/control -o images/
```

On a cluster, [`jobs/trailing.sbatch`](jobs/trailing.sbatch) runs the check and
then the plots as a job array, one task per group of plots that share a pass
over the files.

### From updraft to surface wind

`mechanism` measures each step of one proposed chain, so runs can be compared
step by step: updraft air flux, condensate lifted, cooling, downdraft air flux,
cold pool intensity C, surface pressure rise, strongest wind in the lowest 3 km,
surface wind, width of severe wind, and growth of the severe swath
(`cm1analysis/mechanism.py`). Everything is averaged in coordinates that follow
the gust front, along the whole line, and amounts are per metre of line
(`cm1analysis/frontal.py`). Each figure comes for the whole line and for its
core, the rows within `core_km` of the apex.

- `mechanism_timeseries` and `mechanism_composite` (one run): every step through
  time, and the mean structure against distance from the front.
- `mechanism_compare`: change of each step from the reference run. Its CSV also
  holds the environment (CAPE, lapse rate, shear, mean wind) and quantities that
  explain a step, such as cooling by type and the surface-to-1 km wind ratio.
- `mechanism_links`: each step against the one before it, a point per run, and
  how far each run departs from the common line. A departure marks the step where
  something other than the step before it is at work.
- `mechanism_compare_timeseries`: a line per run, for up to 12 runs.

`-e all` compares every job experiment at once, which the links need: a group of
five runs is too few for a dependable line. Runs with missing fields, no line or
output shorter than `period_s` (default 2-8 h) are named on the figure. A run
without hydrometeors or `cbud*` keeps its other steps; for cooling, compare it
through net microphysical cooling (`mptend`), which every run with that field has. The links
are associations between simulations, not proof of cause. The error bars show
variability in time; how much two runs of the same environment differ by chance
needs a small ensemble.

The first plot of a run reads all of its output and saves small sums under
`<output>/.cache/frontal`; later plots reuse them. Changing a zone option that
the sums depend on (`bin_km`, `line_km`, `core_km`, the front definition,
`thresholds_mps`) rereads the output, while `period_s` and `lead_km` do not. Use
[`jobs/mechanism.sbatch`](jobs/mechanism.sbatch): an array task per run, then the
comparisons.

### Resubmitting a job that ran out of time

By default every run redraws all of its figures. When a plot finishes without
error, it leaves a small record in `<plot folder>/.done/`: one per output time
for per-time plots, and one for the whole run or experiment otherwise. The
record lists the figures it wrote and the options, dpi and fonts used. Records
are written on every run, so add `--skip-existing` when you resubmit:

```bash
cm1plot run planar /path/to/control -c config/local/oscer.yaml --skip-existing
```

A plot is skipped only when its record matches the current settings and every
figure it lists is still on disk. Changing an option, `--dpi`, the fonts or
(for run and experiment plots) `--times`, or adding output files to a run,
draws it again, as does deleting one of its figures. The record does not
notice code changes; delete `.done/` or leave out the flag after changing a
plot. Per-time plots resume time by time. A run- or experiment-scope plot is
skipped only as a whole, so one cut off partway still reads the full run again.
Figures are written under a temporary name and renamed into place, so a killed
job never leaves a truncated image.

Planar plots that build up a history (wind and downdraft swaths, the
reflectivity progression, the run overview) and the run comparisons draw the
full domain, so a swath is never cut off. `extent_km` zooms only the per-time
plan views; `history_extent_km` sets the area of the others.

Titles say where a near-surface field comes from: "diagnosed 10 m" (or 2 m,
surface) for CM1's surface-layer fields u10/v10, t2 and psfc, and "lowest
model level, 50 m" for fields read on the lowest grid level, such as sws,
theta' and the wind when the file has no u10/v10.

Plots run at one of three scopes: once per output **time**, once per **run**
(plots that accumulate through time, such as swaths), or once per
**experiment** (comparisons between runs). `--scope time,run,experiment`
selects which to make. Figures are written to
`<output>/<run or experiment>/<category>/<plot>/<plot>_<run>_<time>s.png`.
A plot that fails is reported at the end and the rest still run; the exit
status is nonzero if anything failed.

CM1's output namelist decides which fields a file holds. Every plot declares
the fields it reads, so the pipeline runs whatever a file supports and reports
the rest as skipped, with the missing fields named, instead of stopping.

### Configuration

Paths, experiment groups and plot options come from a YAML file. Start from
[`config/example.yaml`](config/example.yaml); put real configurations in
`config/local/`, which git ignores. Paths may use environment variables such
as `$SCRATCH`, and unknown keys are reported as errors.

### HPC jobs

[`jobs/`](jobs/) holds example SLURM scripts with placeholders. Copy them to
`jobs/local/` (ignored) before filling in accounts, emails and paths.
Job scripts should take runs, experiments and times from the config's `jobs:`
block through `cm1plot config <file> <key>` rather than hard-coding them, so a
change to the YAML reaches every job.

## Layout

```
src/cm1analysis/
  io.py           CM1File reader: grid, staggering, field lookup, run file lists
  diagnostics.py  Derived fields: low-level wind, surface pressure, buoyancy, column reductions
  registry.py     Plot registry: required fields, scope, options
  pipeline.py     Runs plots over runs, files and times; contexts passed to plots
  sections.py     Storm-following cross-section placement, storm motion, section cache
  stats.py        Effect sizes and sample statistics (Cohen's d, Cliff's delta, K-S D, ...)
  pressure/       Vertical momentum forcing: Poisson solves for DVPGF and effective buoyancy
  trailing.py     Regions behind the gust front, swath attribution, updraft cores
  trailing_coldpool.py  Cooling by region, arrival composites, parcel trajectories
  frontal.py      Sums by distance from the gust front and height, saved per output file
  mechanism.py    Steps from updraft to surface wind, environment, links between steps
  wind/           Lynch (1989) partition of the horizontal wind on the C-grid
  config.py       YAML configuration
  style.py        Shared colormaps, font sizes and figure saving
  cli.py          cm1plot command
  plots/          One module per category
tests/          pytest suite using small synthetic CM1 files
```

## Development

```bash
pytest              # tests; no model output needed
ruff check .        # lint
ruff format .       # format
```

CI runs both on every push and pull request.

## License

[MIT](LICENSE)
