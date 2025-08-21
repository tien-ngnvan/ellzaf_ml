import os
import torch
import logging

from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint

from models.ghostfacenetsv1 import GhostFaceNetsV1
from models.ghostfacenetsv2 import GhostFaceNetsV2
from tools.arguments import training_args
from tools.datasets import FaceDataModulePL
from engine import LitModel


LOGGER = logging.getLogger("Face Recognition")


def main(args):
    try:
        if args.use_wandb:
            track_logger = WandbLogger(
                project=args.project_wandb,
                name=args.display_name_wandb,
                log_model=False,
            )
            LOGGER.info("--> Initialized WandbLogger for logging.")
        else:
            track_logger = TensorBoardLogger(
                save_dir=os.path.join(args.output, "logs"), name="tensorboard"
            )
            LOGGER.info("--> Initialized TensorBoard for logging.")
    except Exception as e:
        LOGGER.error(f"Failed to initialize WandbLogger: {e}")
        raise RuntimeError("Setup logger initialization failed") from e

    # setup dataset
    datamodule = FaceDataModulePL(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.data_workers,
    )
    num_cls = datamodule.num_classes()

    model_checkpoint = ModelCheckpoint(
        save_top_k=3,
        monitor="val/acc",
        mode="max",
        save_weights_only=True,
        dirpath=os.path.join(args.output, "train", "weights"),
        filename="e{epoch:02d}-f{val/acc:.2f}",
        auto_insert_metric_name=False,
    )

    dist = False
    devices, accelerator, strategy = 1, "gpu", "auto"
    if args.device == "cpu":
        accelerator = "cpu"
    elif len(args.device.split(",")) > 1:
        try:
            devices = len([int(d) for d in args.device.split(",")])
            strategy = "fsdp"  # "ddp_find_unused_parameters_true"
            dist = True
        except ValueError as exc:
            raise ValueError(
                "Invalid device format. Use 'cpu', or GPU indices like '0' or '0,1,2'"
            ) from exc

    # setup trainer kwargs
    trainer_kwargs = {
        "max_epochs": args.epochs,
        "accelerator": accelerator,
        "devices": devices,
        "callbacks": [model_checkpoint],
        "strategy": strategy,
        "log_every_n_steps": args.logging_step,
        "logger": track_logger,
        "precision": "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed",
        "enable_progress_bar": True,
        "use_distributed_sampler": False,  # set False for ptln auto use BatchSampler default
        "gradient_clip_val": 1.0,
        # "accumulate_grad_batches": max(1, args.global_batch_size // args.batch_size),
        "benchmark": True,
    }

    if args.model_type.lower() == "ghostfacenetv1":
        model = GhostFaceNetsV1()
    elif args.model_type.lower() == "ghostfacenetv2":
        model = GhostFaceNetsV2()
    else:
        raise NotImplementedError(f"Does not support model {args.model_type}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\n\nTotal parameters: {num_params:,}")
    print(f"Memory (float32): {num_params * 4 / (1024**3):.2f} GB")
    print("Num classes: ", num_cls)

    litmodel = LitModel(config=args, model=model, num_classes=num_cls, dist=dist)
    trainer = Trainer(**trainer_kwargs)

    trainer.fit(litmodel, datamodule=datamodule)


if __name__ == "__main__":
    opt = training_args()

    main(opt)
