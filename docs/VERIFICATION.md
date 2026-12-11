# Verification

Checked on December 11, 2026 with Python 3.12.

## Automated tests

`python -m unittest test_workbench -v`: **3 tests passed**.

## Run and interaction checks

- python workbench.py --epochs 10: trained all four configurations and reproduced the selected Wider 256 model, 0.9 policy threshold and 97.82% clean test accuracy.
- JavaScript DOM checks: stress-condition and actual-digit filters update the error gallery and confusion matrix.
- The older MLflow coursework script and its unequal historical training budgets remain separate from the current equal-budget experiment.

Interface interactions were checked with a JavaScript DOM runtime against the actual pages and running APIs. This checks controls and application logic; it does not establish native browser layout or rendering.
