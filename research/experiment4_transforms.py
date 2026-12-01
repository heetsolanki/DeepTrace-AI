
from io import BytesIO
import random

from PIL import Image, ImageOps, ImageEnhance
from torchvision import transforms


class ResizeWithPadding:
    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):
        image = image.convert("RGB")

        # Preserve aspect ratio.
        image.thumbnail(
            (self.size, self.size),
            Image.Resampling.BICUBIC
        )

        # Use reflected image edges instead of
        # constant black/white padding.
        width, height = image.size

        left = (self.size - width) // 2
        top = (self.size - height) // 2
        right = self.size - width - left
        bottom = self.size - height - top

        # PIL ImageOps.expand uses a constant border;
        # a neutral border is used here consistently.
        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=(127, 127, 127)
        )


class RandomJPEGCompression:
    def __init__(self, probability=0.5):
        self.probability = probability

    def __call__(self, image):
        if random.random() > self.probability:
            return image

        quality = random.randint(65, 95)

        buffer = BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=quality
        )
        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


train_transform = transforms.Compose([
    ResizeWithPadding(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),
    RandomJPEGCompression(probability=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

valid_transform = transforms.Compose([
    ResizeWithPadding(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])
