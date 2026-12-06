# Additional threshold experiments

Sections 6.4 and 7.7 of the revised manuscript describe two exploratory convenience samples. Table 2A maps to tasks.csv, Tables 7 and 8 to the two task summaries in Forest_16_Task_Results.xlsx, and Table 9 to the grouped output below. The first ten rows and last six rows identify the two samples. The five-task original selection pilot is separate.

From the repository root, install requirements.txt and run:

    python extension16/check.py

This checks all four sheets against the distributed tables and recomputes policy comparisons from splits.csv. Each row is a test comparison. Loss is per 1,000 observations with hypothetical false-negative cost five and false-positive cost one. Negative delta favours D. Hits count agreement with the cheaper fixed rule on test. Repeats overlap. The 87/96 figure describes policy choices, not prediction accuracy.

## Optional model refit

Exact processed inputs are required. Redistribution permission and source histories are unconfirmed. No raw records are distributed. For each row in tasks.csv, copy the File input to a private directory under the ID with suffix .csv, preserving bytes. Expected SHA-256 values are in splits.csv. Use Python 3.12 and run:

    python extension16/refit.py /path/to/private_inputs

The script checks hashes, removes listed fields, excludes all rows in repeated predictor groups, and uses stratified 60/20/20 splits with three seeds. It fits imputation only on training rows. Positive label is 1. Each forest has 100 trees. Select chooses W or D by validation loss, breaking ties toward W. G and TunedT tune weighted and ordinary scores over validation thresholds including constant actions. The script compares refits with archived outputs and leaves inputs unchanged.

The first screen used the supplied audit inclusion flag, at most 12,000 rows, at least 80 positives and zero reported duplicate rows. Two candidates were held out for an unmatched file and uncertain predictor timing. Six further tasks were chosen by inspection. Original preprocessing, group independence and outcome timing are incompletely documented. Airline filtering removed 307 of 724 rows. Rice prevalence was deliberately altered. These experiments support descriptive comparisons only.
