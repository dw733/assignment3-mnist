"""Replay my saved local baseline metrics in TensorBoard without retraining."""

import argparse
import csv
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

METRICS = ("accuracy", "val_accuracy", "loss", "val_loss")
HISTORY = Path(__file__).resolve().parent / "assets" / "local-baseline-epochs.csv"


def replay(logdir):
    logdir.mkdir(parents=True, exist_ok=False)
    writer = EventFileWriter(str(logdir))
    try:
        with HISTORY.open(newline="", encoding="utf-8") as history:
            for row in csv.DictReader(history):
                metrics = [Summary.Value(tag=key, simple_value=float(row[key])) for key in METRICS]
                writer.add_event(Event(step=int(row["epoch"]), summary=Summary(value=metrics)))
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=Path("tensorboard_logs/local_baseline"))
    args = parser.parse_args()
    try:
        replay(args.logdir)
    except FileExistsError:
        parser.error("Choose a new --logdir or use the existing logs in TensorBoard.")
    print(f"Saved TensorBoard events to {args.logdir}")
