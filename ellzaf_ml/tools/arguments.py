import argparse


def training_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="ghostfacenetv1", help="")
    parser.add_argument(
        "--weights",
        type=str,
        default="./weights/ghostfacenetv1.ckpt",
        help="initial weights path",
    )
    parser.add_argument("--epochs", type=int, default=100, help="total training epochs")
    parser.add_argument("--device", type=str, default="0", help="")
    parser.add_argument("--output", type=str, default="outputs", help="")

    # logging
    parser.add_argument("--use-wandb", action="store_true", help="")
    parser.add_argument("--project-wandb", type=str, default="GhostFaceNet", help="")
    parser.add_argument("--display-name-wandb", type=str, default="training", help="")
    parser.add_argument(
        "--logging_step", type=int, default=100, help="Log train/val loss"
    )

    # data
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="total batch size for all GPUs, -1 for autobatch",
    )
    parser.add_argument("--do-train", action="store_true", help="Do training")
    parser.add_argument("--do-eval", action="store_true", help="Do eval")
    parser.add_argument("--do-test", action="store_true", help="Do test")
    parser.add_argument("--data-workers", type=int, default=8, help="")

    # optimizer
    parser.add_argument(
        "--warmup", type=float, default=0.1, help="warmup epoch training"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Base learning rate."
    )
    parser.add_argument(
        "--lrf", type=float, default=1e-3, help="Final LR factor for schedulers."
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        help="Optimizer type (e.g. SGD, Adam, AdamW).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-8,
        help="Numerical stability term for optimizer.",
    )
    parser.add_argument(
        "--beta1", type=float, default=0.9, help="Adam beta1 (1st moment)."
    )
    parser.add_argument(
        "--beta2", type=float, default=0.999, help="Adam beta2 (2nd moment)."
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.05, help="L2 weight decay."
    )

    return parser.parse_args()
