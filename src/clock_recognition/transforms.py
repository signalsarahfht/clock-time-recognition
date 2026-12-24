"""Apply any deterministic dial crop before resizing and augmentation."""

from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class TwoScales:
    """Apply both resizes to the same localized RGB image."""

    def __init__(self):
        self.views = [build_transforms(size=s) for s in (224, 256)]

    def __call__(self, image):
        return tuple(view(image) for view in self.views)


def build_transforms(train=False, size=224, strong=False, dial_crop=False, tta=False):
    if size <= 0:
        raise ValueError("size must be positive")
    ops = [T.Resize((size, size), antialias=True)]
    if dial_crop:
        from .dial import DialCrop
        ops.insert(0, DialCrop())
    if tta:
        if train or size != 224 or not dial_crop:
            raise ValueError("TTA requires a 224px dial model in evaluation mode")
        return T.Compose([ops[0], TwoScales()])
    if train and strong:
        # Pad before rotating/cropping so the crop mostly removes padding.
        fill = tuple(round(255 * v) for v in MEAN)
        ops.extend([
            T.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.20),
            T.RandomApply([T.Pad(round(size * 0.14), fill=fill),
                           T.RandomRotation(10, interpolation=InterpolationMode.BILINEAR, fill=fill),
                           T.RandomResizedCrop(size, scale=(0.96, 1.0), ratio=(0.98, 1.02),
                                               antialias=True)], p=0.6),
        ])
    elif train:
        # At +/- 3 degrees, scale <= .94 keeps even the corners inside.
        ops.extend([
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            T.RandomApply([T.RandomAffine(
                degrees=3, scale=(0.88, 0.94), interpolation=InterpolationMode.BILINEAR,
                fill=tuple(round(255 * v) for v in MEAN),
            )], p=0.5),
        ])
    return T.Compose([*ops, T.ToTensor(), T.Normalize(MEAN, STD)])
