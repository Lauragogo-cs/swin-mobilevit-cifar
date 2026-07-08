# transforms.py
import torchvision.transforms as T

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_train_transform(augmentation: str = "weak"):
    """
    augmentation: "weak" | "strong"
    """
    if augmentation == "strong":
        return T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.1),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
            T.RandomErasing(scale=(0.02, 0.25), p=0.5),
        ])
    else:
        return T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])



def get_test_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
