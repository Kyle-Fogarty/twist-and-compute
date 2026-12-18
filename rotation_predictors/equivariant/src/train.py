import argparse
import os

try:
    from src.dataset import OrientationDataModule
    from src.model import OrientationClassifier
except ModuleNotFoundError:
    from dataset import OrientationDataModule
    from model import OrientationClassifier


def main():
    os.environ.setdefault("TENSORBOARD_NO_TF", "1")

    try:
        from pytorch_lightning import Trainer
        from pytorch_lightning.callbacks import ModelCheckpoint
        from pytorch_lightning.loggers import CSVLogger
    except Exception:
        from lightning.pytorch import Trainer
        from lightning.pytorch.callbacks import ModelCheckpoint
        from lightning.pytorch.loggers import CSVLogger

    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=500)
    parser.add_argument("--limit_train_batches", type=int, default=5000)
    parser.add_argument("--limit_val_batches", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--ckpt_path", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    logger = CSVLogger(save_dir="lightning_logs", name="equivariant")

    checkpoint_best = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        filename="best-{epoch:03d}-{val_loss:.4f}",
        save_top_k=1,
    )
    checkpoint_last = ModelCheckpoint(
        filename="last-{epoch:03d}",
        save_last=True,
    )

    model = OrientationClassifier(learning_rate=args.learning_rate)
    datamodule = OrientationDataModule(batch_size=args.batch_size, num_workers=args.num_workers)

    trainer = Trainer(
        max_epochs=args.max_epochs,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        logger=logger,
        callbacks=[checkpoint_best, checkpoint_last],
    )
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=args.ckpt_path)


if __name__ == "__main__":
    main()
