import os
import torch
import threading
import numbers
import numpy as np
import mxnet as mx
import queue as Queue

from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class Generator(threading.Thread):
    def __init__(self, generator, max_prefetch=6):
        super().__init__()
        self.queue = Queue.Queue(max_prefetch)
        self.generator = generator
        self.daemon = True
        self.start()

    def run(self):
        for image in self.generator:
            self.queue.put(image)
        self.queue.put(None)

    def __next__(self):
        next_item = self.queue.get()
        if next_item is None:
            raise StopIteration

        return next_item

    def __iter__(self):
        return self


class MXFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        super().__init__()
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self.root_dir = root_dir
        path_imgrec = os.path.join(root_dir, "train.rec")
        path_imgidx = os.path.join(root_dir, "train.idx")
        self.imgrec = mx.recordio.MXIndexedRecordIO(path_imgidx, path_imgrec, "r")

        s = self.imgrec.read_idx(0)
        header, _ = mx.recordio.unpack(s)
        if header.flag > 0:
            self.header0 = (int(header.label[0]), int(header.label[1]))
            self.imgidx = np.array(range(1, int(header.label[0])))
        else:
            self.imgidx = np.array(list(self.imgrec.keys))

    def __getitem__(self, index):
        idx = self.imgidx[index]
        s = self.imgrec.read_idx(idx)
        header, img = mx.recordio.unpack(s)
        label = header.label
        if not isinstance(label, numbers.Number):
            label = label[0]
        label = torch.tensor(label, dtype=torch.long)
        sample = mx.image.imdecode(img).asnumpy()
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, label

    def __len__(self):
        return len(self.imgidx)

    def get_num_class(self):
        return self.header0[1] if hasattr(self, "header0") else None


class FaceDataLoader(DataLoader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.stream = torch.cuda.Stream(device=self.device)

    def __iter__(self):
        self.iter = super().__iter__()
        self.iter = Generator(self.iter)
        self.preload()

        return self

    def preload(self):
        self.batch = next(self.iter, None)
        if self.batch is None:
            return None

        if isinstance(self.batch, (list, tuple)):
            with torch.cuda.stream(self.stream):
                self.batch = [b.to(self.device, non_blocking=True) for b in self.batch]
        else:
            with torch.cuda.stream(self.stream):
                self.batch = self.batch.to(self.device, non_blocking=True)

    def __next__(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        if self.batch is None:
            raise StopIteration

        batch = self.batch
        self.preload()

        return batch


class FaceDataModulePL(LightningDataModule):
    def __init__(self, data_dir, batch_size: int = 256, num_workers: int = 8):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_dataset, self.val_dataset = None, None
        self.test_dataset = None

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = MXFaceDataset(
                root_dir=os.path.join(self.data_dir, "train")
            )
            # self.val_dataset = MXFaceDataset(
            #     root_dir=os.path.join(self.data_dir, "val")
            # )

        if stage == "validate":
            self.val_dataset = MXFaceDataset(
                root_dir=os.path.join(self.data_dir, "val")
            )

        if stage == "test":
            self.test_dataset = MXFaceDataset(
                root_dir=os.path.join(self.data_dir, "test")
            )

    def train_dataloader(self):
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
        )

    def num_classes(self):
        if self.train_dataset is None:
            self.setup("fit")
        return self.train_dataset.get_num_class()
