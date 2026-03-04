# utils/transforms.py
"""
Transformations d'images pour l'entraînement et l'inférence
"""

from torchvision import transforms

def get_train_transforms(image_size=224):
    """
    Transformations pour l'entraînement (avec augmentation)
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        )
    ])

def get_val_transforms(image_size=224):
    """
    Transformations pour la validation/test (sans augmentation)
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def get_inference_transforms(image_size=224):
    """
    Transformations pour l'inférence (prédiction)
    """
    return get_val_transforms(image_size)