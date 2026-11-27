"""Image augmentation for CPU workers."""
import numpy as np


def augment(task):
    """Return original, rotated, reflected and noisy images for (index, image)."""
    index, image = task
    rng = np.random.default_rng(index + 42)
    noisy = np.clip(image + rng.normal(0, 0.04, image.shape), 0, 1)
    return index, np.stack([image, np.rot90(image), np.fliplr(image),
                            noisy]).astype(np.float32)
