import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import os
import tempfile
import matplotlib.pyplot as plt
from gradcam_pp import GradCAMPlusPlus
from model_loader import get_class_name

# Image processing constants
IMG_SIZE = 224

# Normalization parameters
NORMALIZE_MEAN = [0.5] * 3
NORMALIZE_STD = [0.5] * 3

# Define transforms
val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_image(image_input):
    """
    Preprocess an image for model inference.
    
    Args:
        image_input: Either a PIL Image, file path (str), or Streamlit UploadedFile
        
    Returns:
        tuple: (tensor, original_pil_image) - preprocessed tensor and original image
    """
    # Handle different input types
    if isinstance(image_input, str):
        # File path
        img = Image.open(image_input).convert("RGB")
    elif hasattr(image_input, 'read'):
        # Streamlit UploadedFile
        img = Image.open(image_input).convert("RGB")
    else:
        # Already a PIL Image
        img = image_input.convert("RGB")
    
    # Apply transforms
    tensor = val_transforms(img).unsqueeze(0).to(device)
    
    return tensor, img


def predict(model, tensor):
    """
    Generate prediction from the model.
    
    Args:
        model: PyTorch model in evaluation mode
        tensor: Input tensor of shape (1, 3, 224, 224)
        
    Returns:
        tuple: (class_name, confidence) - predicted class and confidence score
    """
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, pred_idx = probabilities.max(1)
        
        pred_idx = pred_idx.item()
        confidence = confidence.item()
        class_name = get_class_name(pred_idx)
    
    return class_name, confidence


def generate_gradcam_heatmap(model, tensor, original_image_path, output_dir=None):
    """
    Generate Grad-CAM++ heatmap for model interpretability.
    
    Args:
        model: PyTorch model
        tensor: Input tensor of shape (1, 3, 224, 224)
        original_image_path: Path to original image file
        output_dir: Directory to save heatmap (default: temp directory)
        
    Returns:
        str: Path to saved heatmap image
    """
    if output_dir is None:
        output_dir = tempfile.gettempdir()
    
    # Get the target layer (layer4 of ResNet18)
    target_layer = model.layer4[-1]
    
    # Initialize Grad-CAM++
    grad_cam = GradCAMPlusPlus(model, target_layer)
    
    # Generate heatmap (already returns numpy array)
    heatmap_np = grad_cam(tensor)
    
    # Load original image
    original_img = Image.open(original_image_path).convert("RGB")
    original_img_resized = original_img.resize((IMG_SIZE, IMG_SIZE))
    original_np = np.array(original_img_resized)
    
    # Normalize heatmap to 0-1
    heatmap_min = heatmap_np.min()
    heatmap_max = heatmap_np.max()
    if heatmap_max > heatmap_min:
        heatmap_norm = (heatmap_np - heatmap_min) / (heatmap_max - heatmap_min)
    else:
        heatmap_norm = heatmap_np
    
    # Resize heatmap to match image size
    from cv2 import resize, INTER_LINEAR
    heatmap_resized = resize(heatmap_norm[0], (IMG_SIZE, IMG_SIZE), interpolation=INTER_LINEAR)
    
    # Create overlay
    heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]
    
    # Blend heatmap with original image
    alpha = 0.5
    overlay = (alpha * heatmap_colored + (1 - alpha) * (original_np / 255.0))
    overlay = (overlay * 255).astype(np.uint8)
    
    # Save heatmap
    output_path = os.path.join(output_dir, "gradcam_heatmap.png")
    Image.fromarray(overlay).save(output_path)
    
    return output_path
