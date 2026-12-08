
from PIL import Image, ImageOps
from torchvision import transforms

preprocess_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def prepare_rgb_image(pil_image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(pil_image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba_image = image.convert("RGBA")
        background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba_image).convert("RGB")
    return image.convert("RGB")


def preprocess_image(pil_image):
    image = prepare_rgb_image(pil_image)
    return preprocess_pipeline(image)
