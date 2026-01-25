import torch
import torch.nn as nn
from torchvision import models
import os

# Class mapping from notebook
CLASS_MAP = {
    "No Impairment": 0,
    "Very Mild Impairment": 1,
    "Mild Impairment": 2,
    "Moderate Impairment": 3,
}

IDX_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}

def load_model(model_path="best_resnet18_alzheimer.pth"):
    """
    Load the pre-trained ResNet18 model for Alzheimer's MRI classification.
    
    Args:
        model_path (str): Path to the saved model weights
        
    Returns:
        model: PyTorch model in evaluation mode
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize ResNet18 with ImageNet weights
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Replace final layer to match 4 classes
    model.fc = nn.Linear(model.fc.in_features, 4)
    
    # Load the trained weights
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        raise FileNotFoundError(f"Model weights file not found at {model_path}")
    
    model = model.to(device)
    model.eval()
    
    return model


def get_class_name(class_idx):
    """
    Convert class index to class name.
    
    Args:
        class_idx (int): Class index
        
    Returns:
        str: Class name
    """
    return IDX_TO_CLASS.get(class_idx, "Unknown")
