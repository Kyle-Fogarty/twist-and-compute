import numpy as np
import pytorch_lightning as pl
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms


class OrientationStreamingDataset(IterableDataset):
    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform

    def __iter__(self):
        for item in self.dataset:
            image = item["image"]
            if image.mode != "RGB":
                image = image.convert("RGB")

            rotation_idx = np.random.randint(0, 4)
            rot_degrees = rotation_idx * 90

            if rot_degrees > 0:
                image = image.rotate(rot_degrees, expand=True)

            if self.transform:
                image = self.transform(image)

            yield image, rotation_idx


class OrientationDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=32, num_workers=4):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
            self.train_ds_stream = self.train_ds_stream.shuffle(seed=42, buffer_size=1000)

            self.val_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)

            self.train_dataset = OrientationStreamingDataset(self.train_ds_stream, transform=self.transform)
            self.val_dataset = OrientationStreamingDataset(self.val_ds_stream, transform=self.transform)

        if stage == "test":
            self.test_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
            self.test_dataset = OrientationStreamingDataset(self.test_ds_stream, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers)
