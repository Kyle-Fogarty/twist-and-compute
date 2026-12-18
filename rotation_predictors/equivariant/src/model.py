import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from escnn import gspaces
from escnn import nn as enn
from torchmetrics import Accuracy


class C4EquivariantBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.r2_act = gspaces.rot2dOnR2(N=4)
        self.input_type = enn.FieldType(self.r2_act, 3 * [self.r2_act.trivial_repr])

        self.block1 = self._block(self.input_type, out_reps=16)
        self.pool1 = enn.PointwiseAvgPool(self.block1.out_type, kernel_size=2, stride=2)

        self.block2 = self._block(self.pool1.out_type, out_reps=24)
        self.pool2 = enn.PointwiseAvgPool(self.block2.out_type, kernel_size=2, stride=2)

        self.block3 = self._block(self.pool2.out_type, out_reps=32)
        self.pool3 = enn.PointwiseAvgPool(self.block3.out_type, kernel_size=2, stride=2)

        self.block4 = self._block(self.pool3.out_type, out_reps=32)

        # Output a single regular representation: 4 channels/logits for C4.
        self.logit_type = enn.FieldType(self.r2_act, [self.r2_act.regular_repr])
        self.logit_conv = enn.R2Conv(self.block4.out_type, self.logit_type, kernel_size=1, bias=True)

    def _block(self, in_type: enn.FieldType, out_reps: int) -> enn.SequentialModule:
        out_type = enn.FieldType(self.r2_act, out_reps * [self.r2_act.regular_repr])
        return enn.SequentialModule(
            enn.R2Conv(in_type, out_type, kernel_size=3, padding=1, bias=False),
            enn.InnerBatchNorm(out_type),
            enn.ReLU(out_type, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = enn.GeometricTensor(x, self.input_type)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.pool2(x)
        x = self.block3(x)
        x = self.pool3(x)
        x = self.block4(x)
        x = self.logit_conv(x)

        # Spatial global average pooling; channel dimension remains 4 (C4 logits).
        logits = F.adaptive_avg_pool2d(x.tensor, output_size=1).squeeze(-1).squeeze(-1)
        return logits


class OrientationClassifier(pl.LightningModule):
    def __init__(self, num_classes=4, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()

        if num_classes != 4:
            raise ValueError("C4-equivariant head expects num_classes=4 for rotations {0, 90, 180, 270}.")

        self.model = C4EquivariantBackbone()
        self.criterion = nn.CrossEntropyLoss()
        self.accuracy = Accuracy(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = self.accuracy(logits, y)

        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = self.accuracy(logits, y)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = self.accuracy(logits, y)

        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
