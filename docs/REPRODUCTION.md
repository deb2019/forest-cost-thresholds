# When does lowering the threshold help after cost weighting in random forests?

Start with the Guide sheet of [Forest_Final_Results.xlsx](../Forest_Final_Results.xlsx). It maps tables and figures to the supplied results. Figure 1 is analytic. All numeric summaries use the units defined in the paper. No raw third-party data are redistributed. Dataset citations and identifiers appear in references 29–37.

## Recommended workflow

From the repository root use `python reproduce.py check --offline` after installing requirements. Use `python reproduce.py full --workers 2` to refit. The runner verifies the archived inputs, works in a fresh directory under runs and leaves the repository files untouched. A full run checks the nine source hashes and compares regenerated CSV values at absolute and relative tolerances of 1e-9. Ties and platform differences can matter, so investigate any discrepancy.

## Manual checks in a disposable copy

Use Python 3.12 in an isolated environment. Run commands from an extracted working copy. Scripts overwrite generated files. Preserve an untouched copy for comparison. These checks need no model fitting or data download once packages are installed.

    python -m pip install -r verification/requirements.txt
    cd exploration
    python validate.py
    cd ../verification
    python verify.py
    python recover.py
    cd ..
    python diagnostics.py
    python audit_v2.py
    python theory_checks.py
    python check_tables.py
    python results.py
    python figures.py

These manual commands overwrite outputs. Use the runner for a clean, isolated verification. The first check enumerates 348 small grids and checks the paired decomposition. The next two checks test 30,000 rational comparisons and six examples. results.py checks coverage totals, loss containment, the five-seed sign result, and agreement with shared runs in decision.csv. It writes the workbook. figures.py writes five PNG and vector PDF pairs. Query-level auditing requires refitting.

For an individual decision, import recover from verification/recover.py. Calling recover('.4',2,4,4,4) uses mean 0.4, two trees, multiplier range [4,4] and miss cost 4. It returns [1/7,1/4] and an unresolved decision. Decimal strings preserve exact inputs. Use half_width='.005' for hundredth rounding.

## Manual refitting in a disposable copy

Use Linux or Windows Subsystem for Linux with gzip supporting Unix .Z files. Scripts fetch public UCI archives. For offline runs place the ZIP files named in each sources.sha256 in that directory. Check downloads there with sha256sum -c sources.sha256. Run the following from the package root after installing dependencies. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. WORKERS controls parallelism in the main fitting scripts. Set WORKERS=1 on memory-limited systems. No GPU is required.

    cd exploration
    python mechanism.py
    python external.py
    python validate.py
    cd ..
    python extra.py
    cd verification
    python experiment.py
    python phase.py
    python loss.py
    python pilot.py
    python verify.py
    python recover.py
    cd ..
    python diagnostics.py
    python audit_v2.py
    python theory_checks.py
    python check_tables.py
    python results.py
    python figures.py

The explicit bootstrap implementation matters. Replacing it with another forest implementation may alter sampling or voting. Floating-point ties can vary with platform. The mathematical rule alerts on equality. The extension deliberately leaves near-boundary archive comparisons unresolved. The earlier exploratory ambiguity calculation treats endpoints within tolerance as alerts.

## Reading the files

Exploration contains the four initial tasks and two simulation families. Original means heating. Paired differences are left minus right per 1,000. For simulated cohorts the common Bayes regret benchmark cancels in paired differences. Blank interval columns on measured tasks reflect overlapping splits. Diagnostics yes_ex and no_ex partition the change from W to D according to agreement of added alerts with R.

Verification contains five further public tasks and the Gaussian stress tests. APS means Scania, Sat means Landsat. RF uses uniform bootstrap and weighted tree fitting. ET randomises splits. WB samples by weight and then fits without extra weights. W uses a half cutoff, D applies the query cost threshold to the weighted score, R applies it to the recount and T to the ordinary forest. G tunes a constant cutoff. H calibrates weighted logits with log cost, C calibrates ordinary logits and Iso uses isotonic calibration. Preserve the string None when importing decision.csv. APS challenge totals equal 10 FP + 500 FN.

In coverage.csv, Jensen is the simple interval, Counts stores pure vote counts, TreeScores retains individual scores and Direct retains the recount mean. Precision −1 is unrounded. Width is in score units. Errors measure disagreement with direct recount among resolved actions. Repeated queries are dependent. phase.csv reports percentage point gains across nested prefixes on a fixed test set.

In loss.csv the original action is also available. Lower and upper bound realised R minus D loss per 1,000. Actual is computed from full leaves. The bounds describe missing information on this batch. They are not confidence intervals. Five APS seeds share the test cases. All conclusions are retrospective.

## New validation comparison

Run verification/pilot.py from its own folder for a full refit. It regenerates the longer RF runs for the five measured extension tasks, adds validation-only policy selection and tunes the ordinary score with the same cutoff search as G. It checks W, D and G against decision.csv. The columns ending in _old permit direct comparison. The break-even column is missing if no miss cost is avoided. No model is refit when interpreting this multiplier.

From the package root, diagnostics.py reads these archived fits. Each transfer rule learns on validation summaries of the four other tasks. It chooses D above a threshold on direction times the feature. Both orientations and constant predictions are available. The objective uses equal task normalisation by the sum of absolute validation gaps. A strict improvement replaces the current best, with tolerance 1e-12. The target validation feature is observable without target labels. Select uses those labels. No test loss enters fitting. Test data influenced the research question through earlier analyses, so the pilot is exploratory.

comparison.csv reports the number at or below the smaller test cost of W and D. For rules restricted to W and D this counts correct policy choices. An unrestricted comparator can beat both. The reference best_pair uses hindsight. macro_excess averages differences within task before giving each task equal weight. Counts pool configurations, so these summaries answer different questions. See the manuscript for scope and study limitations.

Figure files in order are interval, sim, phase_gain and loss_range. The introductory schematic is mechanism.

## Final audit

By default check_tables.py reads docs/table_snapshot.json. Pass an optional matching Word file as its first argument to parse the original tables directly. The numerical audit reads Tables 2–6 directly and compares selected textual results against explicit targets. It does not parse arbitrary prose. Table 1 is a literature comparison. extra.py obtains full dataset counts and independently refits the ordinary Scania model, scanning validation cutoffs directly. It writes cohorts.csv and tuned_aps.csv. Run it from the package root after making source data available in the two subfolders, or let the loaders download them.

The historical refit_audit.csv records a comparison with the earlier archived version. Fourteen files matched byte for byte. In two pilot files the position of the policy named None changed. Every parsed cell matched exactly after ordering columns by name. This record is not regenerated by the analysis. The paper rounds exact halfway table entries to even. Stored CSV precision is retained in the calculations. Workbook display precision is adjustable.

theory_checks.py verifies symbolic identities, heterogeneous leaf examples and exhaustive small batches. verify.py checks 30,000 rational cutoff instances. recover.py treats supplied pure votes as known and permits the remaining votes to range over the closed unit interval. If the counts are exhaustive, this relaxation can include impossible endpoints. Verify compatibility of the remaining sum with (0,b) whenever b mixed votes are required. The action test on rounded scores is conservative. A missing action is labelled unresolved, never imputed as a negative prediction.

The archive experiments include simulated repeated queries and direct-storage controls. Agreement with the recount is an implementation check. The five-task selection study is exploratory. Costs are normalised unless explicitly labelled as original Scania challenge totals. None of these checks verifies operational savings.

For integrity, run sha256sum -c SHA256SUMS before regenerating outputs. Raw third-party data are not distributed. SHA256SUMS covers analytical scripts, requirements, the snapshot, results and figures. The two sources.sha256 files refer to the nine separate UCI archives. Use a fresh working copy for reruns.
