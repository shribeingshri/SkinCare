"""
explainability.py — Grad-CAM++ Visual Explanations
====================================================
Generates Grad-CAM++ activation maps without leaking forward/backward hooks.
Supports EfficientNet, MobileNetV3, DenseNet, and ResNet backbones.
"""

import base64
from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAMPlusPlus:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_module, _input, output):
            self.activations = output.detach()

        def backward_hook(_module, _grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        tensor_in = input_tensor.clone().detach().requires_grad_(True)

        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                output = self.model(tensor_in)
                if class_idx is None:
                    class_idx = int(torch.argmax(output, dim=1).item())

                score = output[0, class_idx]
                score.backward()

                if self.gradients is None or self.activations is None:
                    return np.zeros((7, 7), dtype=np.float32)

                gradients = self.gradients[0]
                activations = self.activations[0]

                g2 = gradients ** 2
                g3 = gradients ** 3
                sum_activations = torch.sum(activations, dim=(1, 2), keepdim=True)
                alpha_denom = 2 * g2 + sum_activations * g3 + 1e-7
                alpha = g2 / alpha_denom

                weights = torch.sum(alpha * torch.clamp(gradients, min=0), dim=(1, 2))
                cam = torch.sum(weights[:, None, None] * activations, dim=0)
                cam = F.relu(cam).detach().cpu().numpy()

                if cam.max() > 0:
                    cam = (cam - cam.min()) / (cam.max() - cam.min())
                else:
                    cam = np.zeros_like(cam)

                return cam
        finally:
            self.model.zero_grad(set_to_none=True)
            self.close()


def _resolve_target_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "features"):
        if hasattr(model.features, "denseblock4"):
            return model.features.denseblock4
        return model.features[-1]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    return list(model.children())[-2]


def _apply_jet_colormap(cam_2d: np.ndarray) -> np.ndarray:
    """Apply JET colormap (blue -> cyan -> green -> yellow -> red)."""
    x = np.clip(cam_2d, 0, 1)
    r = np.clip(1.5 - np.abs(x * 4.0 - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(x * 4.0 - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(x * 4.0 - 1.0), 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return np.uint8(255 * rgb)


def generate_gradcam_maps(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_pil_img: Image.Image,
    class_idx: int | None = None,
) -> dict:
    """
    Generate Heatmap, Overlay, and Attention Mask base64 data URIs for a given
    image tensor and target class index.
    """
    try:
        target_layer = _resolve_target_layer(model)
        cam_extractor = GradCAMPlusPlus(model, target_layer)
        cam = cam_extractor.generate(input_tensor, class_idx)

        img_np = np.array(original_pil_img.convert("RGB"))
        h, w, _ = img_np.shape

        cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        cam_resized = np.array(cam_pil, dtype=np.float32) / 255.0

        heatmap_rgb = _apply_jet_colormap(cam_resized)
        overlay_rgb = (img_np * 0.6 + heatmap_rgb * 0.4).astype(np.uint8)

        mask = (cam_resized > 0.3).astype(np.float32)[:, :, None]
        attention_mask_rgb = (img_np * mask + (1 - mask) * (img_np * 0.25)).astype(np.uint8)

        def to_b64(rgb_array: np.ndarray) -> str:
            pil_image = Image.fromarray(rgb_array)
            buffer = BytesIO()
            pil_image.save(buffer, format="JPEG", quality=85)
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"

        return {
            "heatmap": to_b64(heatmap_rgb),
            "overlay": to_b64(overlay_rgb),
            "attention_mask": to_b64(attention_mask_rgb),
            "available": True,
        }

    except Exception as e:
        return {
            "heatmap": None,
            "overlay": None,
            "attention_mask": None,
            "available": False,
            "error": str(e),
        }
