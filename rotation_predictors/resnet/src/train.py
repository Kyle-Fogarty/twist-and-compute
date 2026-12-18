import torch
from pytorch_lightning.cli import LightningCLI
from src.dataset import OrientationDataModule
from src.model import OrientationClassifier

def main():
    cli = LightningCLI(
        OrientationClassifier,
        OrientationDataModule,
        save_config_callback=None,
        run=True,
        args=["fit", "--trainer.max_epochs", "500", "--trainer.limit_train_batches", "5000", "--trainer.limit_val_batches", "500"] 
        # Default args can be overridden by command line
    )

if __name__ == "__main__":
    main()
