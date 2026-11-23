# MNIST Digit Classification

I trained a neural network to recognize handwritten digits, then compared four training setups instead of relying on one score. I used TensorFlow and Keras for training and MLflow on DagsHub to track the settings, metrics, and saved models.

My selected model got **97.87% accuracy on 10,000 held-out test images** in the DagsHub run. I picked it using validation accuracy before I checked the test set.

## What I compared

Every run used the same 48,000 training images and 12,000 validation images. I scaled each pixel to a value from 0 to 1.

| Run | Hidden layers | Optimizer | Epochs | Final validation accuracy |
| --- | --- | --- | ---: | ---: |
| **Baseline** | 128 | Adam | 50 | **97.925%** |
| Wider | 256 | Adam | 10 | 97.542% |
| Deeper | 128 → 64 | Adam | 10 | 96.808% |
| SGD | 128 | SGD | 10 | 97.242% |

The baseline had the highest final validation accuracy, but the wider model had lower validation loss. That stood out to me because two metrics can give different answers about which model is doing better. The baseline also had 50 epochs while the other runs had 10. I’d give them the same number of epochs if I wanted to compare just the architecture or optimizer.

[Training script](assignment3_mnist.py) · [Experiment report](https://github.com/dw733/Ai-data-course-work/blob/main/mnist/Report.md) · [DagsHub project](https://dagshub.com/dw733/assignment3-mnist-mlflow)

## What the learning curves showed me

![Training and validation accuracy and loss over 50 epochs from the separate local baseline run](assets/tensorboard-learning-curves.png)

This chart uses my **separate local baseline run**. I replayed the 50 saved epoch values as TensorBoard events and exported the curves. Training accuracy reached 100% while validation accuracy stayed around 98%. The training loss kept dropping while validation loss rose later in the run. I’d watch validation loss if I were choosing when to stop training.

## Run it locally

The training script uses 64-bit Python 3.10–3.12 and runs on the CPU. Set up an isolated environment and install the requirements.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose the activation command for your OS. The first training run downloads MNIST.

```powershell
$env:MNIST_TRACKING_MODE = "local"
python assignment3_mnist.py
```

On macOS or Linux, use `MNIST_TRACKING_MODE=local python assignment3_mnist.py`. Local runs save the MLflow database and results inside `assignment3_results/windows_cpu_local/`.

To explore the chart in TensorBoard without retraining, run these commands and open `http://localhost:6006`.

```bash
python replay_tensorboard.py
tensorboard --logdir tensorboard_logs
```

The [saved epoch values](assets/local-baseline-epochs.csv) come from the notebook’s training output, rounded as originally printed.
