# swin_model.py
import timm
import torch.nn as nn


def create_swin_tiny(num_classes: int = 10,
                     pretrained: bool = True,
                     linear_probe: bool = False) -> nn.Module:
    """
    Create a Swin-Tiny (patch4, window7, 224) model using timm.
    If linear_probe=True, freeze backbone and keep classifier trainable only.
    """
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )

    if linear_probe:
        for p in model.parameters():
            p.requires_grad = False
            
        if hasattr(model, "head") and isinstance(model.head, nn.Linear):
            model.head.weight.requires_grad = True
            model.head.bias.requires_grad = True
        else:
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    for p in module.parameters():
                        p.requires_grad = True
                    break

    return model
