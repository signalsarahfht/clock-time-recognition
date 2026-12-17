"""Keep the whole dial. No horizontal/vertical flips or random crops."""

from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transforms(train=False, size=224):
    if size <= 0:
        raise ValueError("size must be positive")
    ops = [T.Resize((size, size), antialias=True)]
    if train:
        # At +/- 3 degrees, scale <= .94 keeps even the corners inside.
        ops.extend([
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            T.RandomApply([T.RandomAffine(
                degrees=3, scale=(0.88, 0.94), interpolation=InterpolationMode.BILINEAR,
                fill=tuple(round(255 * v) for v in MEAN),
            )], p=0.5),
        ])
    return T.Compose([*ops, T.ToTensor(), T.Normalize(MEAN, STD)])
