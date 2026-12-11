# MNIST Classification and Confidence Evaluation

[![Project checks](https://github.com/dw733/mnist-classification-evaluation/actions/workflows/workbench.yml/badge.svg)](https://github.com/dw733/mnist-classification-evaluation/actions/workflows/workbench.yml)

I extended the MNIST experiment beyond a single accuracy score. The workbench compares four networks under the same training budget, investigates confident mistakes and measures what happens when the model requests human review.

**Open [workbench.html](workbench.html) after downloading or cloning the repository.** It is self-contained and needs no server, login or CDN. Choose an input condition and actual digit to inspect the error gallery.

## The new comparison

Every model uses 10 epochs, batch size 128 and the same 48,000 training images. The remaining original training images are split into 6,000 selection and 6,000 calibration images. The separate 10,000-image MNIST test set is evaluated after model selection.

- Model family is selected by final selection accuracy, then loss.
- The confidence threshold is chosen on calibration data to maximise acceptance while meeting a 1% calibration error target.
- Clean and stress results do not change the selected family or threshold.
- Equal epochs and batches do not imply equal compute; parameter counts and measured training times are recorded.

The recorded run selects **Wider 256**. Clean test accuracy is **97.82%**. At confidence threshold **0.9**, the policy accepts **95.29%** of test images with **0.619%** error among accepted images. Rotation stress raises accepted error above the calibration target; the workbench shows that failure.

[Complete evidence](workbench_artifacts/evidence.json) · [Experiment code](workbench.py) · [Policy tests](test_workbench.py)

## Reproduce it

Use a separate Python 3.10–3.12 virtual environment for the TensorFlow dependencies.

```bash
python -m pip install -r requirements-workbench.txt
python workbench.py --epochs 10
python -m unittest test_workbench -v
```

The first run downloads MNIST. All training and evaluation run locally. The report and evidence JSON are regenerated. The selected checkpoint is saved locally and excluded from Git.

## Why the errors matter

The gallery shows selected high-confidence mistakes, not a representative random sample. The confusion matrix uses the full selected condition. Rotation, blur and reduced contrast retain the original labels but change input quality. Softmax confidence is not calibrated certainty, and the calibration target is not a future guarantee.

MNIST does not establish performance on work forms, maintenance records or other documents. It is an educational test bed for evaluation and review decisions.

## Original coursework

The original [MLflow training script](assignment3_mnist.py), [coursework report](docs/coursework-report.md) and [DagsHub runs](https://dagshub.com/dw733/assignment3-mnist-mlflow) are retained. Their 50-epoch baseline versus 10-epoch alternatives are historical runs, separate from the equal-budget workbench.

The historical learning-curve image comes from a separate local baseline, not the new workbench.

![Historical local-baseline learning curves](assets/tensorboard-learning-curves.png)

[Walkthrough](docs/INTERVIEW_GUIDE.md). Implementation and documentation used AI assistance.

[Verification record](docs/VERIFICATION.md)
