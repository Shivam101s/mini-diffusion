import torch
from torchvision import datasets, transforms


def cifar10_dataloader(root: str, batch_size: int, num_workers: int = 4) -> torch.utils.data.DataLoader:
    transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # scale to [-1, 1]
        ]
    )
    dataset = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
    )
