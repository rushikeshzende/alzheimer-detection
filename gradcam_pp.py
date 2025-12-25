import torch
import torch.nn.functional as F

class GradCAMPlusPlus:
    """
    Stable PyTorch 2.x safe Grad-CAM++ implementation.
    Uses ONLY full backward hooks.
    """

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Clean old hooks if Streamlit reloaded file
        if hasattr(self.target_layer, "_forward_hooks"):
            self.target_layer._forward_hooks.clear()
        if hasattr(self.target_layer, "_backward_hooks"):
            self.target_layer._backward_hooks.clear()
        if hasattr(self.target_layer, "_forward_pre_hooks"):
            self.target_layer._forward_pre_hooks.clear()
        if hasattr(self.target_layer, "_backward_pre_hooks"):
            self.target_layer._backward_pre_hooks.clear()
        if hasattr(self.target_layer, "_full_backward_hooks"):
            self.target_layer._full_backward_hooks.clear()

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        # Safe hooks: only one type
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor, target_category=None):
        bsz = input_tensor.shape[0]

        # Forward
        outputs = self.model(input_tensor)

        if target_category is None:
            target_category = torch.argmax(outputs, dim=1)

        scores = outputs[torch.arange(bsz), target_category]

        self.model.zero_grad()
        scores.sum().backward(retain_graph=True)

        A = self.activations       # feature maps
        dA = self.gradients        # gradients wrt feature maps

        eps = 1e-8

        d2 = dA ** 2
        d3 = dA ** 3

        sumA = (A * d3).sum(dim=(2, 3), keepdim=True)

        alpha = d2 / (2 * d2 + sumA + eps)

        weights = (alpha * F.relu(dA)).sum(dim=(2, 3), keepdim=True)

        cam = (weights * A).sum(dim=1)
        cam = F.relu(cam)

        # Normalize each CAM
        cams = []
        for i in range(bsz):
            c = cam[i]
            c_min, c_max = c.min(), c.max()
            c = (c - c_min) / (c_max - c_min + eps)
            cams.append(c.unsqueeze(0))

        return torch.cat(cams, dim=0).cpu().numpy()
