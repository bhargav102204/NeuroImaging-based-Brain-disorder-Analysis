"""
LIME (Local Interpretable Model-agnostic Explanations) for 2D images
"""
import os
import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries
import cv2


class LIMEExplainer:
    """LIME explainer for 2D image classification"""

    def __init__(self, predict_fn, class_names=None):
        self.predict_fn = predict_fn
        self.class_names = class_names
        self.explainer = lime_image.LimeImageExplainer()

    def explain(self, image, top_labels=1, num_samples=None):
        if num_samples is None:
            num_samples = int(os.environ.get("LIME_NUM_SAMPLES", "300"))

        explanation = self.explainer.explain_instance(
            image,
            self.predict_fn,
            top_labels=top_labels,
            hide_color=0,
            num_samples=int(num_samples)
        )

        return explanation

    def get_visualization(self, image, explanation, label, positive_only=True):
        """Get LIME visualization with boundaries overlay."""

        temp, mask = explanation.get_image_and_mask(
            label=label,
            positive_only=positive_only,
            num_features=8,
            hide_rest=False
        )

        # Ensure image is in [0,1]
        if temp.max() > 1.0:
            temp = temp / 255.0

        # Overlay boundaries on original image
        overlay = mark_boundaries(temp, mask, color=(1, 1, 0))
        overlay = (overlay * 255).astype(np.uint8)

        return {
            'lime_img': overlay,
            'mask': mask
        }


def extract_slices_from_3d(volume_array, slice_indices=None):
    """Extract representative 2D slices from 3D volume for LIME analysis."""
    depth = volume_array.shape[0]
    middle = depth // 2

    if slice_indices is None:
        slice_indices = [
            max(0, middle - 10),
            middle,
            min(depth - 1, middle + 10)
        ]

    slices = []
    for idx in slice_indices:
        if 0 <= idx < depth:
            slice_2d = volume_array[idx]

            slice_norm = (slice_2d - slice_2d.min()) / (
                slice_2d.max() - slice_2d.min() + 1e-8
            )

            slice_rgb = np.stack([slice_norm] * 3, axis=-1)

            slices.append({
                'slice_index': idx,
                'slice_array': slice_rgb,
                'original': slice_2d
            })

    return slices


def create_lime_predict_wrapper_keras(model, target_size=(224, 224)):
    """Create prediction wrapper for Keras models."""
    def predict_fn(images):
        if images.shape[1:3] != target_size:
            resized = np.array([
                cv2.resize(img, target_size) for img in images
            ])
        else:
            resized = images

        predictions = model.predict(resized, verbose=0)
        return predictions

    return predict_fn


def create_lime_predict_wrapper_pytorch_volume_slice(
    model, device, base_volume, slice_index
):
    """LIME predict_fn for a 3D model by perturbing one axial slice."""
    import torch

    if base_volume.ndim != 3:
        raise ValueError("base_volume must be 3D (D,H,W)")

    d, h, w = base_volume.shape
    base = base_volume.astype(np.float32)

    def predict_fn(images):
        probs = []
        model.eval()

        with torch.no_grad():
            for img in images:
                slice_2d = img[..., :3].mean(axis=-1).astype(np.float32)

                if slice_2d.shape != (h, w):
                    slice_2d = cv2.resize(
                        slice_2d, (w, h), interpolation=cv2.INTER_NEAREST
                    )

                vol = base.copy()
                vol[slice_index] = slice_2d

                vol_tensor = (
                    torch.from_numpy(vol)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )

                out = model(vol_tensor)
                p = torch.softmax(out, dim=1).cpu().numpy()[0]
                probs.append(p)

        return np.array(probs)

    return predict_fn


def generate_lime_for_image(
    model,
    image_array,
    original_img,
    predict_wrapper_fn,
    predicted_class,
    class_names=None
):
    """Generate LIME explanation for 2D image."""
    lime_input = image_array[0]
    if lime_input.max() > 1.0:
        lime_input = lime_input / 255.0

    explainer = LIMEExplainer(predict_wrapper_fn, class_names)

    explanation = explainer.explain(
        lime_input,
        top_labels=1,
        num_samples=int(os.environ.get("LIME_NUM_SAMPLES", "300"))
    )

    vis = explainer.get_visualization(
        lime_input,
        explanation,
        predicted_class
    )

    return {
        'lime_img': vis['lime_img'],
        'mask': vis['mask']
    }
