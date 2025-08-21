import torch
import torch.nn as nn

from torch.optim import lr_scheduler
from lightning.pytorch import LightningModule
from tools.loss import ArcfaceLoss
from tools.optimizers import get_pretrain_param_groups


class LitModel(LightningModule):
    def __init__(
        self,
        config,
        model,
        s: int = 64,
        m: float = 0.5,
        num_classes: int = 0,
        dist: bool = False,
    ):
        super().__init__()
        self.model = model
        self.config = config
        self.dist = dist

        # classification head
        in_features = getattr(self.model, "out_features", 512)  # mặc định 512-dim
        self.fc = nn.Linear(in_features, num_classes, bias=False)
        self.criterion = ArcfaceLoss(scale=s, margin2=m)

    def forward(self, x, labels=None):
        embeddings = self.model(x)  # (N, 512)

        embeddings = nn.functional.normalize(embeddings, dim=1)

        if labels is not None:
            weight = nn.functional.normalize(self.fc.weight, dim=1)
            logits = torch.matmul(embeddings, weight.t())
            loss = self.criterion(logits, labels)

            return loss, logits, embeddings

        return embeddings

    def training_step(self, batch, batch_idx):
        imgs, labels = batch
        loss, _, _ = self(imgs, labels)

        self.log(
            "train/loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            logger=True,
            sync_dist=self.dist,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, labels = batch
        loss, logits, _ = self(imgs, labels)

        acc = (logits.argmax(dim=1) == labels).float().mean()

        self.log(
            "val/loss",
            loss,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            logger=True,
            sync_dist=self.dist,
        )

        self.log(
            "val/acc",
            acc,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            logger=True,
            sync_dist=self.dist,
        )

        return loss

    def configure_optimizers(self):
        skip, skip_keywords = set(), set()
        if hasattr(self.model, "no_weight_decay"):
            skip = self.model.no_weight_decay()
        if hasattr(self.model, "no_weight_decay_keywords"):
            skip_keywords = self.model.no_weight_decay_keywords()

        parameters = get_pretrain_param_groups(self.model, skip, skip_keywords)

        optimizer = torch.optim.AdamW(
            parameters,
            eps=self.config.epsilon,
            betas=(self.config.beta1, self.config.beta2),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        warmup_epochs = (
            int(self.config.epochs * self.config.warmup)
            if self.config.warmup > 0
            else 0
        )

        def lf(epoch):
            if epoch < warmup_epochs:
                # Linear warmup: 0 -> 1
                return epoch / float(max(1, warmup_epochs))
            else:
                # Linear decay: 1 -> lrf
                progress = (epoch - warmup_epochs) / float(
                    max(1, self.config.epochs - warmup_epochs)
                )
                return (1 - progress) * (1.0 - self.config.lrf) + self.config.lrf

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
