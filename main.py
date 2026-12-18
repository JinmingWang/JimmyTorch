"""SampleCNN on MNIST. Run this file directly or queue main.train from the project root.

For the six-column editor, choose Experiment and the SampleCNN template.
For custom setup, choose train(). The dashboard discovers plain top-level
train functions with named parameters and literal defaults in any root .py file.
"""

from pathlib import Path

from Datasets import DEVICE
from JimmyExperiment import JimmyExperiment
from JimmyTrainer import JimmyTrainer


def train(run_name: str = "sample_cnn_baseline", *, n_epochs: int = 10,
          lr: float = 1e-5, batch_size: int = 64,
          eval_interval: int = 1, eval_unit: str = "epoch",
          comments: str = "Training SampleCNN on MNIST") -> JimmyTrainer:
    """Train synchronously. Use queue.add(train, ...) to submit the same call."""
    experiment = JimmyExperiment(comments=comments, dir_name=run_name)
    experiment.optimizer_cfg.lr = lr
    experiment.train_set_cfg.batch_size = batch_size
    experiment.constants.update(n_epochs=n_epochs, eval_interval=eval_interval,
                                eval_unit=eval_unit, early_stop_lr=1e-6)
    return experiment.start()


def test(run_folder: str, set_name: str = "test") -> None:
    """Evaluate the best checkpoint separately from training and validation."""
    folder = Path(run_folder)
    experiment = JimmyExperiment(comments=f"MNIST {set_name} set")
    model = experiment.model_cfg.build()
    model.loadFrom(folder / "best.pth")
    model.to(DEVICE)

    experiment.test_set_cfg.set_name = set_name
    report = experiment.test(model, experiment.test_set_cfg.build())
    output = folder / f"test_report_{set_name}.csv"
    report.to_csv(output, index=False)
    print(f"Saved {output}")
    print(f"Mean loss {report['Eval/Main'].mean():.4f}")
    if len(report) > 1:
        print(f"Standard deviation {report['Eval/Main'].std():.4f}")


if __name__ == "__main__":
    # Importing this module in a queue worker must never start an extra run.
    trainer = train()
    test(trainer.save_dir)
