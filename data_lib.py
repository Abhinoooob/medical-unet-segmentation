import glob
import os
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, 
    Resized, ScaleIntensityd, EnsureTyped, Lambdad
)
from monai.data import Dataset, DataLoader

def get_data_loader(img_path, msk_path, batch_size=8, shuffle=True):
    images = sorted(glob.glob(img_path))
    masks = sorted(glob.glob(msk_path))
    data_dicts = [{"image": i, "label": m} for i, m in zip(images, masks)]

    transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Lambdad(keys=["image"], func=lambda x: x[:1, ...]),
        Lambdad(keys=["label"], func=lambda x: (x[:1, ...] > 0).float()), 
        ScaleIntensityd(keys=["image"]),
        Resized(keys=["image", "label"], spatial_size=(512, 512)),
        EnsureTyped(keys=["image", "label"]),
    ])

    ds = Dataset(data=data_dicts, transform=transforms)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)