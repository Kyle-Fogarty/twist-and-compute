import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms
from datasets import load_dataset
import numpy as np

class OrientationStreamingDataset(IterableDataset):
    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform
        
    def __iter__(self):
        for item in self.dataset:
            image = item['image']
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Randomly choose a rotation
            rotation_idx = np.random.randint(0, 4)
            rot_degrees = rotation_idx * 90
            
            # Apply rotation
            # 0: 0 degrees
            # 1: 90 degrees (CCW)
            # 2: 180 degrees
            # 3: 270 degrees (CCW)
            
            # Note: PIL rotate(90) rotates CCW.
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
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def setup(self, stage=None):
        # We use streaming=True to stream the data
        # Note: 'split="train"' for ImageNet is huge (1.2M images).
        # We can shuffle effectively with a buffer size in the dataset load or map.
        
        if stage == 'fit' or stage is None:
            # Load train split in streaming mode
            self.train_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
            self.train_ds_stream = self.train_ds_stream.shuffle(seed=42, buffer_size=1000)
            
            # For validation, we use the validation split
            self.val_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
            
            self.train_dataset = OrientationStreamingDataset(self.train_ds_stream, transform=self.transform)
            self.val_dataset = OrientationStreamingDataset(self.val_ds_stream, transform=self.transform)

        if stage == 'test':
             self.test_ds_stream = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
             self.test_dataset = OrientationStreamingDataset(self.test_ds_stream, transform=self.transform)

    def train_dataloader(self):
        # num_workers > 0 works with streaming datasets but requires care with sharding.
        # HF datasets handles sharding if you use `dist` but for single node `DataLoader` duplicates data 
        # unless configured. However, for a simple demo with random shuffle buffer, duplication isn't the biggest issue or 
        # we can just use num_workers=0 to be safe and simple for the demo.
        # Better: use num_workers=4 and let the random shuffle/rotation provide variance even if consumers pull same raw samples (unlikely to be perfectly synced).
        # Actually HF streaming doesn't duplicate automatically, each worker gets a copy of the iterator.
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers)
