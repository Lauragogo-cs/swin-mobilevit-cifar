# dataset.py
import random
from typing import Tuple

import torchvision
from torch.utils.data import Subset
from transforms import get_train_transform, get_test_transform


def _build_few_shot_subset(dataset, num_classes: int, few_shot: int):
    targets = dataset.targets  # list[int]
    indices = []
    for c in range(num_classes):
        cls_idx = [i for i, t in enumerate(targets) if t == c]
        sampled = random.sample(cls_idx, few_shot)
        indices.extend(sampled)
    return Subset(dataset, indices)


def get_cifar10(augmentation: str = "weak", few_shot: int = 0):
    train_transform = get_train_transform(augmentation)
    test_transform = get_test_transform()

    trainset = torchvision.datasets.CIFAR10(
        root="./data/cifar10",
        train=True,
        download=True,
        transform=train_transform,
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data/cifar10",
        train=False,
        download=True,
        transform=test_transform,
    )

    if few_shot > 0:
        trainset = _build_few_shot_subset(trainset, num_classes=10, few_shot=few_shot)

    return trainset, testset


def get_cifar100(augmentation: str = "strong"):
    train_transform = get_train_transform(augmentation)
    test_transform = get_test_transform()

    trainset = torchvision.datasets.CIFAR100(
        root="./data/cifar100",
        train=True,
        download=True,
        transform=train_transform,
    )
    testset = torchvision.datasets.CIFAR100(
        root="./data/cifar100",
        train=False,
        download=True,
        transform=test_transform,
    )
    return trainset, testset
