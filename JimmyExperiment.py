"""Single-process experiment shared by main.train and the queue's Experiment editor."""

from copy import copy
from datetime import datetime
import inspect
import os

import pandas as pd
from rich import print as rprint
import torch

from Datasets import DEVICE, MNISTSampleDataset
from DynamicConfig import DynamicConfig
from JimmyTrainer import JimmyTrainer
from Models import SampleCNN
from Training._evaluation import trainer_options
from Training.ExperimentManager import ExperimentLogger, DEFAULT_SERVER_PORT
from Training.ExperimentManager.model_profile import record_model_profile


class JimmyExperiment:
    """Configure an experiment without building the model or loading any data."""

    def __init__(self, comments: str, dir_name: str = None):
        self.comments = comments
        self.run_mode = "new"
        self.dir_name = dir_name if dir_name is not None else datetime.now().strftime("%y%m%d_%H%M%S")

        # The editor reads these assignments without importing project code.
        self.optimizer_cfg = DynamicConfig(torch.optim.Adam, lr=1e-5)
        self.model_cfg = DynamicConfig(SampleCNN, mixed_precision=False, compile_model=False, clip_grad=0.0)
        self.train_set_cfg = DynamicConfig(MNISTSampleDataset, set_name="train", batch_size=64, shuffle=True)
        self.eval_set_cfg = DynamicConfig(MNISTSampleDataset, set_name="eval", batch_size=64, shuffle=False)
        self.test_set_cfg = DynamicConfig(MNISTSampleDataset, set_name="test", batch_size=64, shuffle=False)

        self.lr_scheduler_cfg = DynamicConfig(torch.optim.lr_scheduler.ReduceLROnPlateau,
                                              mode="min", factor=0.5, threshold=1e-7, patience=10)
        self.constants = {
            "n_epochs": 100,
            "moving_avg": 100,
            "eval_interval": 1,
            "eval_unit": "epoch",
            "early_stop_lr": 0.0,
            "save_dir": None,
            "log_dir": None,
            "experiment_manager_server_port": DEFAULT_SERVER_PORT,
            "enable_tensorboard": False,
        }

        self.trainer_type = JimmyTrainer

        # Compatibility for scripts that still customize one shared dataset_cfg.
        self.dataset_cfg = copy(self.train_set_cfg)
        self.dataset_cfg.remove("set_name")
        self._dataset_defaults = vars(self.dataset_cfg).copy()

    def _training_configs(self):
        if vars(self.dataset_cfg) == self._dataset_defaults:
            return self.train_set_cfg, self.eval_set_cfg
        train, validation = copy(self.dataset_cfg), copy(self.dataset_cfg)
        train.set_name, validation.set_name = "train", "eval"
        return train, validation

    def _model_config(self):
        cfg = copy(self.model_cfg)
        # Older models may configure their own optimizer and accept no optimizer keywords.
        params = inspect.signature(cfg.cls).parameters
        if "optimizer_cls" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
            if not hasattr(cfg, "optimizer_cls"):
                cfg.optimizer_cls = self.optimizer_cfg.cls
            if not hasattr(cfg, "optimizer_args"):
                cfg.optimizer_args = self.optimizer_cfg.arguments()
        return cfg

    def __str__(self):
        train, validation = self._training_configs()
        return (f"Experiment{{\n"
                f"\toptimizer={self.optimizer_cfg}\n"
                f"\tmodel={self.model_cfg}\n"
                f"\ttrain_set={train}\n"
                f"\teval_set={validation}\n"
                f"\ttest_set={self.test_set_cfg}\n"
                f"\tlr_scheduler={self.lr_scheduler_cfg}\n"
                f"\tconstants={self.constants}\n}}")

    __repr__ = __str__

    def start(self, checkpoint: str = None) -> JimmyTrainer:
        """Train, validate and profile one run. Testing is a separate, explicit call."""
        trainer_kwargs = trainer_options(self.constants, self.trainer_type)
        rprint(f'[#00ff00]--- Start Experiment "{self.comments}" ---[/#00ff00]')
        train_cfg, eval_cfg = self._training_configs()
        train_set = train_cfg.build()
        eval_set = eval_cfg.build()

        model_cfg = self._model_config()
        model = model_cfg.build().to(DEVICE)
        if self.run_mode == "resume" and checkpoint is None:
            raise ValueError("Resuming a run requires a checkpoint")
        if checkpoint is not None:
            model.loadFrom(checkpoint)

        model.initialize()
        self.lr_scheduler_cfg.optimizer = model.optimizer
        lr_scheduler = self.lr_scheduler_cfg.build()

        # Create Experiment directories with custom or auto-generated name
        if self.constants["save_dir"] is None:
            dataset_name = train_set.__class__.__name__
            model_name = model.__class__.__name__
            save_dir = f"Runs/{dataset_name}/{model_name}/{self.dir_name}/"
            self.constants["save_dir"] = save_dir
        else:
            self.constants["save_dir"] = os.path.join(self.constants["save_dir"], self.dir_name)

        if self.constants["log_dir"] is None:
            self.constants["log_dir"] = self.constants["save_dir"]
        else:
            self.constants["log_dir"] = os.path.join(self.constants["log_dir"], self.dir_name)

        dataset_name = train_set.__class__.__name__
        model_name = model.__class__.__name__
        with ExperimentLogger(
            run_dir=self.constants['log_dir'],
            dataset_name=dataset_name,
            model_name=model_name,
            run_name=self.dir_name,
            mode=self.run_mode,
            save_dir=self.constants['save_dir'],
        ) as exp_logger:
            with open(os.path.join(self.constants['log_dir'], "model_arch.txt"), "w") as f:
                f.write(str(model))

            with open(os.path.join(self.constants['log_dir'], "comments.txt"), "w") as f:
                f.write(self.comments)

            rprint(f"[blue]Save directory: {self.constants['save_dir']}.[/blue]")
            rprint(f"[blue]Log directory: {self.constants['log_dir']}.[/blue]")

            exp_logger.set_comments(self.comments)
            exp_logger.set_model_arch(str(model))
            exp_logger.log_parameter_count(model)
            exp_logger.log_hparams({
                "dataset": str(train_cfg),
                "train_set": str(train_cfg),
                "eval_set": str(eval_cfg),
                "test_set": str(self.test_set_cfg),
                "model": str(model_cfg),
                "lr_scheduler": str(self.lr_scheduler_cfg),
                **{k: v for k, v in self.constants.items() if k not in ("save_dir", "log_dir")},
            })

            trainer_kwargs.update(save_dir=self.constants["save_dir"], log_dir=self.constants["log_dir"])
            trainer = self.trainer_type(train_set=train_set, eval_set=eval_set, model=model,
                                        lr_scheduler=lr_scheduler, exp_logger=exp_logger, **trainer_kwargs)
            trainer.start()
            record_model_profile(model_cfg, model, eval_set, self.constants["log_dir"], self.constants["save_dir"])
            return trainer

    def test(self, model, test_set) -> pd.DataFrame:
        """
        Test the model on a test set and return a detailed report.
        :param model: The trained model.
        :param test_set: The test dataset.
        :return: A pandas DataFrame with test results.
        """
        rprint(f"[blue]Testing on {self.comments}[/blue]")
        model.eval()

        test_losses = {name: torch.zeros(test_set.n_batches).to(DEVICE) for name in model.eval_loss_names}
        for i, data_dict in enumerate(test_set):
            loss_dict, output_dict = model.testStep(data_dict)

            for name in model.eval_loss_names:
                test_losses[name][i] = loss_dict[name]

        test_report = pd.DataFrame.from_dict({name: test_losses[name].cpu().numpy() for name in model.eval_loss_names})
        return test_report
