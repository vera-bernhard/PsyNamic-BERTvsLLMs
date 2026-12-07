# Validation splits of the initial submission (archived)

These `val.csv` files are the copies of the validation splits of the initial PLOS Digital Health submission (PsyNamic, git tag `submission-v1`). In this repository they were only read by `data/analysis.py` (split statistics); no model run used them.
Because of a bug in the split code (`val_idx, val_idx = next(...)` in `model/datahandler.py` of [PsyNamic](https://github.com/Ineichen-Group/PsyNamic), introduced in commit `932e0c9`, 4 Jul 2024), each of them is **identical to the corresponding `test.csv`**:

| Task | Rows |
|---|---|
| data_collection | 96 |
| data_type | 96 |
| number_of_participants | 96 |
| sex_of_participants | 96 |
| relevant | 565 |

All other tasks were not affected.

The corrected `val.csv` files in the task folders were rebuilt on 2 Nov 2026 in PsyNamic (`data/prepared_data/training_round2/`) by rerunning the original split (`prepare_splits`, seed 42) with the fixed code. The rebuilt `train.csv` and `test.csv` were byte-identical to the frozen files, so only `val.csv` changed: it is now the held-out half that had never been used (full data − train − test), disjoint from train and test.
For `relevant`, the corrected validation split has 564 rows (5,642 records = 4,513 train / 564 val / 565 test); the earlier `Val_size` of 565 in `meta.json` was the size of the test copy.

The test sets are unchanged; their checksums are in PsyNamic, `data/prepared_data/training_round2/test_checksums.sha256`.
