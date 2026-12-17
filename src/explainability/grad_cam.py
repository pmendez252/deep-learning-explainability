"""Grad-CAM for the SimpleCNN conv2 output, before ReLU and pooling."""

import torch
from torch.nn import functional as F


def compute_grad_cam(model, image, target_class=None):
    """Return a normalized CPU heatmap and prediction for one (1, H, W) image."""
    captured = {}

    def capture(module, inputs, output):
        captured["activations"] = output
        output.retain_grad()

    model.eval()
    model.zero_grad(set_to_none=True)
    hook = model.conv2.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = model(image.unsqueeze(0).to(next(model.parameters()).device))
            prediction = logits.argmax(dim=1).item()
            if target_class is None:
                target_class = prediction
            logits[0, target_class].backward()
            activations = captured["activations"].detach()
            gradients = captured["activations"].grad.detach()
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0].cpu()
            cam = cam / cam.max().clamp(min=1e-12)
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
    return cam, prediction

