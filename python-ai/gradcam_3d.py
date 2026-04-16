"""
3D Grad-CAM implementation for 3D CNN models (Parkinson's Disease)
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM3D:
    """Generate Grad-CAM visualizations for 3D CNN models"""
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: PyTorch 3D CNN model
            target_layer: The convolutional layer to generate Grad-CAM from
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for given input
        
        Args:
            input_tensor: Input tensor (1, 1, D, H, W)
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            cam: Grad-CAM heatmap same size as input volume
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Generate CAM
        gradients = self.gradients[0]  # (C, D, H, W)
        activations = self.activations[0]  # (C, D, H, W)
        
        # Global average pooling on gradients
        weights = gradients.mean(dim=(1, 2, 3))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)  # (D, H, W)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        
        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        return cam
    
    def generate_slice_heatmaps(self, input_tensor, slice_indices=None, target_class=None):
        """
        Generate 2D heatmap overlays for specific slices
        
        Args:
            input_tensor: Input tensor (1, 1, D, H, W)
            slice_indices: List of slice indices to visualize (if None, uses middle slices)
            target_class: Target class index
        
        Returns:
            list of (original_slice, heatmap, overlay) tuples
        """
        # Generate 3D CAM (in feature-map resolution)
        cam_3d = self.generate(input_tensor, target_class)
        
        # Get input volume
        volume = input_tensor[0, 0].cpu().numpy()
        
        # Resize CAM to match input volume size
        from scipy import ndimage
        zoom_factors = [volume.shape[i] / cam_3d.shape[i] for i in range(3)]
        cam_3d_resized = ndimage.zoom(cam_3d, zoom_factors, order=1)
        
        # Auto-select most important slices from the MIDDLE region (not edges)
        if slice_indices is None:
            depth = volume.shape[0]
            # Only consider slices in the middle 60% of the volume (skip empty edge slices)
            margin = int(depth * 0.2)
            start_idx = max(margin, 1)
            end_idx = min(depth - margin, depth - 1)
            
            # Calculate importance only for middle slices
            importance = cam_3d_resized.sum(axis=(1, 2))
            
            # Get indices of top slices within the valid middle range
            valid_indices = list(range(start_idx, end_idx))
            valid_importance = [(i, importance[i]) for i in valid_indices]
            valid_importance.sort(key=lambda x: x[1], reverse=True)
            
            top_k = min(3, len(valid_importance))
            slice_indices = sorted([v[0] for v in valid_importance[:top_k]])
        
        results = []
        for idx in slice_indices:
            if idx < 0 or idx >= volume.shape[0]:
                continue
            
            # Extract 2D slice
            orig_slice = volume[idx]
            cam_slice = cam_3d_resized[idx]
            
            # Normalize original slice for visualization
            orig_norm = ((orig_slice - orig_slice.min()) / 
                        (orig_slice.max() - orig_slice.min() + 1e-8) * 255).astype(np.uint8)
            
            # Resize CAM to match original slice size
            cam_resized = cv2.resize(cam_slice, (orig_slice.shape[1], orig_slice.shape[0]))
            
            # Normalize CAM per-slice to ensure visible contrast (avoid all-blue)
            cam_min, cam_max = cam_resized.min(), cam_resized.max()
            if cam_max - cam_min > 1e-8:
                cam_resized = (cam_resized - cam_min) / (cam_max - cam_min)
            
            # Apply colormap to CAM
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            
            # Create overlay
            orig_rgb = cv2.cvtColor(orig_norm, cv2.COLOR_GRAY2RGB)
            overlay = cv2.addWeighted(orig_rgb, 0.6, heatmap, 0.4, 0)
            
            slice_importance = float(cam_3d_resized[idx].sum())

            results.append({
                'slice_index': idx,
                'importance': slice_importance,
                'original': orig_norm,
                'heatmap': heatmap,
                'overlay': overlay
            })

        # Sort by importance (descending) for UI
        results.sort(key=lambda x: x.get('importance', 0.0), reverse=True)
        return results


def get_gradcam_for_parkinson_model(model, input_tensor, target_layer_name='features.6'):
    """
    Convenience function to generate Grad-CAM for Parkinson's model
    
    Args:
        model: SimpleCNN3D model
        input_tensor: Input tensor (1, 1, 128, 128, 128)
        target_layer_name: Name of target layer (default: last conv layer)
    
    Returns:
        GradCAM3D instance and 3D CAM heatmap
    """
    # Get target layer
    target_layer = None
    for name, module in model.named_modules():
        if name == target_layer_name:
            target_layer = module
            break
    
    if target_layer is None:
        # Fallback to last Conv3d layer
        for module in model.modules():
            if isinstance(module, torch.nn.Conv3d):
                target_layer = module
    
    # Generate Grad-CAM
    gradcam = GradCAM3D(model, target_layer)
    cam_3d = gradcam.generate(input_tensor)
    
    return gradcam, cam_3d
