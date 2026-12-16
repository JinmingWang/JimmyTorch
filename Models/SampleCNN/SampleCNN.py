from ..JimmyModel import JimmyModel, Any
from ..Basics import FCLayers
from ..Functional import getAutoCast
import torch.nn as nn
import torch
from .components import Block
import matplotlib.pyplot as plt


class SampleCNN(JimmyModel):
    """
    SampleCNN is a simple CNN model for demonstration purposes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.b1 = Block(1, 16)

        self.b2 = Block(16, 64)

        self.flatten = nn.Flatten()

        self.fc = FCLayers([64 * 7 * 7, 256, 10], act=nn.LeakyReLU(inplace=True, negative_slope=0.01))

        self.train_loss_names = ["Train/Main"]
        self.eval_loss_names = ["Eval/Main"]
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.flatten(x)
        return self.fc(x)


    def trainStep(self, data_dict) -> (dict[str, Any], dict[str, Any]):
        with getAutoCast(data_dict["input"], self.mixed_precision):
            output = self(data_dict["input"])
            loss = self.ce_loss(output, data_dict["target"])
        self.backwardOptimize(loss)
        return {"Train/Main": loss.item()}, {"output": output.detach()}


    def evalStep(self, data_dict) -> (dict[str, Any], dict[str, Any]):
        with torch.no_grad():
            output = self(data_dict['input'])
            loss = self.ce_loss(output, data_dict['target'])

        # Generate visualization
        plt.close("all")
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        axes = axes.flatten()

        # Show first 10 images with predictions
        for i in range(min(10, data_dict['input'].shape[0])):
            img = data_dict['input'][i].cpu().squeeze()
            pred_label = torch.argmax(output[i]).item()
            true_label = data_dict['target'][i].item()

            axes[i].imshow(img, cmap='gray')
            axes[i].axis('off')
            color = 'green' if pred_label == true_label else 'red'
            axes[i].set_title(f"Pred: {pred_label}\nTrue: {true_label}", color=color, fontsize=10)

        plt.tight_layout()

        return {"Eval/Main": loss.item()}, {"output": output.detach(), "fig": fig}


    def testStep(self, data_dict) -> (dict[str, Any], dict[str, Any]):
        # Test step only computes metrics without visualization
        with torch.no_grad():
            output = self(data_dict['input']).detach()
            loss = self.ce_loss(output, data_dict['target']).item()
        return {"Eval/Main": loss}, {"output": output.detach()}
