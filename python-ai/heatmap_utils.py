"""
Heatmap visualization utilities for overlaying Grad-CAM on original images
"""
import numpy as np
import cv2
from PIL import Image
import io
import base64


def _ensure_min_size_rgb(img_array, min_size=512):
    """Ensure image is RGB uint8 and at least min_size x min_size."""
    if img_array is None:
        raise ValueError("img_array is None")

    img = img_array

    if img.dtype != np.uint8:
        img = normalize_image_for_display(img)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = img[:, :, :3]

    h, w = img.shape[:2]
    scale = max(min_size / max(1, w), min_size / max(1, h), 1.0)
    if scale > 1.0:
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    return img


def create_heatmap_overlay(original_img, cam_heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Create heatmap overlay on original image
    
    Args:
        original_img: Original image array (H, W) or (H, W, 3)
        cam_heatmap: CAM heatmap normalized to [0, 1]
        alpha: Overlay transparency (0=only original, 1=only heatmap)
        colormap: OpenCV colormap to use
    
    Returns:
        overlay: RGB image with heatmap overlay
    """
    # Ensure original image is RGB
    if len(original_img.shape) == 2:
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    elif original_img.shape[2] == 4:
        original_rgb = original_img[:, :, :3]
    else:
        original_rgb = original_img.copy()
    
    # Normalize original image to [0, 255] uint8
    if original_rgb.max() <= 1.0:
        original_rgb = (original_rgb * 255).astype(np.uint8)
    else:
        original_rgb = original_rgb.astype(np.uint8)
    
    # Resize CAM to match original image size
    if cam_heatmap.shape != original_rgb.shape[:2]:
        cam_resized = cv2.resize(cam_heatmap, 
                                (original_rgb.shape[1], original_rgb.shape[0]))
    else:
        cam_resized = cam_heatmap
    
    # Apply colormap to CAM
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Create overlay
    overlay = cv2.addWeighted(original_rgb, 1 - alpha, heatmap, alpha, 0)
    
    return {
        'overlay': overlay,
        'heatmap': heatmap,
        'original_rgb': original_rgb
    }


def create_side_by_side_visualization(original, heatmap, overlay):
    """
    Create side-by-side visualization of original, heatmap, and overlay
    
    Args:
        original: Original image (H, W, 3)
        heatmap: Heatmap image (H, W, 3)
        overlay: Overlay image (H, W, 3)
    
    Returns:
        Combined image with all three visualizations
    """
    # Ensure all images are the same size
    h, w = original.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    overlay_resized = cv2.resize(overlay, (w, h))
    
    # Stack horizontally
    combined = np.hstack([original, heatmap_resized, overlay_resized])
    
    return combined


def normalize_image_for_display(img):
    """
    Normalize image to [0, 255] uint8 for display
    
    Args:
        img: Image array (any range, any dtype)
    
    Returns:
        Normalized uint8 image
    """
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    return img


def image_to_base64(img_array):
    """
    Convert numpy image array to base64 string for web transfer
    
    Args:
        img_array: Image array (H, W, 3) uint8
    
    Returns:
        Base64 encoded string
    """
    # Convert numpy array to PIL Image
    if img_array.dtype != np.uint8:
        img_array = normalize_image_for_display(img_array)
    
    img_pil = Image.fromarray(img_array)
    
    # Save to bytes buffer
    buffer = io.BytesIO()
    img_pil.save(buffer, format='PNG')
    buffer.seek(0)
    
    # Encode to base64
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    
    return f"data:image/png;base64,{img_base64}"


def save_visualization(img_array, output_path):
    """
    Save visualization to file
    
    Args:
        img_array: Image array (H, W, 3)
        output_path: Path to save image
    """
    # High-quality export requirements:
    # - DPI >= 200
    # - tight layout
    # - interpolation = nearest
    # - min 512x512 px
    img_rgb = _ensure_min_size_rgb(img_array, min_size=512)

    dpi = 220
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        h, w = img_rgb.shape[:2]
        fig_w = max(1.0, w / dpi)
        fig_h = max(1.0, h / dpi)
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        ax = fig.add_subplot(111)
        ax.imshow(img_rgb, interpolation='nearest')
        ax.axis('off')
        plt.tight_layout(pad=0)
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    except Exception:
        # Fallback: direct PNG write
        Image.fromarray(img_rgb).save(output_path)

    print(f"Saved visualization to: {output_path}")


def create_slice_grid(slices_data, cols=3):
    """
    Create grid layout of multiple slice visualizations
    
    Args:
        slices_data: List of image arrays
        cols: Number of columns in grid
    
    Returns:
        Grid image
    """
    if not slices_data:
        return None
    
    # Calculate grid dimensions
    n_images = len(slices_data)
    rows = (n_images + cols - 1) // cols
    
    # Get image dimensions
    h, w = slices_data[0].shape[:2]
    
    # Create empty grid
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    
    # Fill grid
    for idx, img in enumerate(slices_data):
        row = idx // cols
        col = idx % cols
        
        # Ensure image is RGB and uint8
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.dtype != np.uint8:
            img = normalize_image_for_display(img)
        
        # Resize if needed
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        
        # Place in grid
        grid[row*h:(row+1)*h, col*w:(col+1)*w] = img
    
    return grid


def add_text_label(img, text, position='top', bg_color=(0, 0, 0), 
                   text_color=(255, 255, 255), font_scale=0.6, thickness=2):
    """
    Add text label to image
    
    Args:
        img: Image array
        text: Text to add
        position: 'top' or 'bottom'
        bg_color: Background color (R, G, B)
        text_color: Text color (R, G, B)
        font_scale: Font size
        thickness: Text thickness
    
    Returns:
        Image with text label
    """
    img_copy = img.copy()
    h, w = img_copy.shape[:2]
    
    # Get text size
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Create background rectangle
    padding = 10
    rect_h = text_h + baseline + 2 * padding
    
    if position == 'top':
        y_start = 0
        y_end = rect_h
        text_y = text_h + padding
    else:  # bottom
        y_start = h - rect_h
        y_end = h
        text_y = h - padding - baseline
    
    # Draw background
    cv2.rectangle(img_copy, (0, y_start), (w, y_end), bg_color, -1)
    
    # Draw text (centered)
    text_x = (w - text_w) // 2
    cv2.putText(img_copy, text, (text_x, text_y), font, 
               font_scale, text_color, thickness, cv2.LINE_AA)
    
    return img_copy
