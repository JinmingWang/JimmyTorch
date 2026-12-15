from .TensorBoardManager import TensorBoardManager
from .TrainingQueue import TrainingQueue

__all__ = ["MovingAvg", "MovingAvgGroup", "TensorBoardManager", "TrainingQueue"]

try:
    from .ProgressManager import ProgressManager
except ModuleNotFoundError as error:
    if error.name != "rich":
        raise
else:
    __all__.append("ProgressManager")


def __getattr__(name):
    # Queue-only processes never need to load PyTorch.
    if name in ("MovingAvg", "MovingAvgGroup"):
        from . import MovingAverage
        return getattr(MovingAverage, name)
    raise AttributeError(name)
