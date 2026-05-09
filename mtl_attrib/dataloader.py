"""Dataset constructors for release image benchmarks."""

from torchvision import datasets, transforms


def get_celeba(img_size: int = 64, fuzzy: bool = False):
    """Return train, validation, and test splits for CelebA.

    Args:
        img_size: Spatial size used when resizing images.
        fuzzy: Whether to use the normalized center-crop transform historically
            used by the fuzzy-label experiments.
    """
    data_root = "./data"
    image_size = img_size
    if fuzzy:
        celeba_data = datasets.CelebA(data_root,
                                    download=False,
                                    split = 'train',
                                    transform=transforms.Compose([
                                        transforms.Resize(image_size),
                                        transforms.CenterCrop(image_size),
                                        transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                            std=[0.5, 0.5, 0.5])

                                    ]))
    else:
        celeba_data = datasets.CelebA(data_root,
                                    download=False,
                                    split = 'train',
                                    transform=transforms.Compose([
                                        transforms.Resize(image_size),
                                        transforms.ToTensor()
                                    ]))
    celeba_data2 = datasets.CelebA(data_root,
                                download=False,
                                split = 'valid',
                                transform=transforms.Compose([
                                    transforms.Resize(image_size),
                                    transforms.CenterCrop(image_size),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                        std=[0.5, 0.5, 0.5])
                                ]))

    celeba_data3 = datasets.CelebA(data_root,
                                download=False,
                                split = 'test',
                                transform=transforms.Compose([
                                    transforms.Resize(image_size),
                                    transforms.CenterCrop(image_size),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                        std=[0.5, 0.5, 0.5])
                                ]))
    return celeba_data, celeba_data2, celeba_data3

