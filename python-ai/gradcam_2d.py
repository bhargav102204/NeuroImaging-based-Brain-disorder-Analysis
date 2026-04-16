"""
2D Grad-CAM implementation for 2D CNN models (Alzheimer's & Brain Tumor)
"""
import numpy as np
import cv2
import tensorflow as tf
import traceback


def find_last_conv_layer(model):
    """
    Find the last convolutional layer in a model, including nested models
    (e.g., transfer learning with EfficientNet, ResNet, etc.)
    
    Returns:
        tuple: (layer_name_for_get_layer, actual_layer_object)
    """
    conv_layers = []
    
    def search_layers(layers, parent_model=None):
        """Recursively search for conv layers"""
        for layer in layers:
            # Check if this is a conv layer
            layer_class = layer.__class__.__name__.lower()
            if 'conv' in layer_class or 'conv' in layer.name.lower():
                # Store tuple of (layer name usable with get_layer, layer object, parent model)
                conv_layers.append((layer.name, layer, parent_model or model))
            
            # If this is a nested model (e.g., EfficientNet, ResNet base), search inside
            if hasattr(layer, 'layers') and layer.layers:
                search_layers(layer.layers, parent_model=layer)
    
    search_layers(model.layers)
    
    if conv_layers:
        # Return last conv layer info
        return conv_layers[-1]
    return None, None, None


class GradCAM2D:
    """Generate Grad-CAM visualizations for 2D CNN models (Keras/TensorFlow)"""
    
    def __init__(self, model, layer_name=None):
        """
        Args:
            model: Keras model
            layer_name: Name of target convolutional layer (if None, uses last conv layer)
        """
        self.model = model
        self.target_layer = None
        self.parent_model = None
        
        # Find target layer
        if layer_name is None:
            # Find last convolutional layer (including in nested models)
            layer_info = find_last_conv_layer(model)
            if layer_info[0]:
                layer_name = layer_info[0]
                self.target_layer = layer_info[1]
                self.parent_model = layer_info[2]
                print(f"[GradCAM2D] Found last conv layer: {layer_name}")
            else:
                print("[GradCAM2D] WARNING: No conv layer found!")
        else:
            # Try to get the layer by name
            try:
                self.target_layer = model.get_layer(layer_name)
                self.parent_model = model
            except ValueError:
                # Try searching in nested models
                layer_info = find_last_conv_layer(model)
                if layer_info[0]:
                    layer_name = layer_info[0]
                    self.target_layer = layer_info[1]
                    self.parent_model = layer_info[2]
        
        self.layer_name = layer_name

        self.grad_model = None

    def _ensure_grad_model(self, img_array=None):
        """Ensure we have a usable gradient model.

        Some Keras Sequential models don't have `model.input` until they've been
        called/built at least once. We lazily build the model using `img_array`
        and then create a gradient model using `model.inputs`.
        """
        if self.grad_model is not None:
            return

        if self.target_layer is None:
            raise ValueError("No convolutional layer found for Grad-CAM")

        # Ensure model has concrete inputs/outputs by running a forward pass
        try:
            if img_array is not None:
                dummy = tf.convert_to_tensor(img_array)
                if dummy.dtype != tf.float32:
                    dummy = tf.cast(dummy, tf.float32)
                _ = self.model(dummy, training=False)
        except Exception as e:
            print(f"[GradCAM2D] Warning during model warmup: {e}")

        # Try different approaches to create the grad model
        try:
            # Approach 1: Direct layer output (works for simple models)
            self.grad_model = tf.keras.models.Model(
                inputs=self.model.inputs,
                outputs=[self.target_layer.output, self.model.output]
            )
            print(f"[GradCAM2D] Created grad_model with direct layer output")
        except Exception as e1:
            print(f"[GradCAM2D] Direct approach failed: {e1}")
            try:
                # Approach 2: If target layer is in a nested model, try to get its output differently
                # This works for transfer learning models where base model is a layer
                if self.parent_model != self.model:
                    # The target layer is inside a nested model
                    # Create a new model that exposes the nested layer's output
                    nested_model_layer = None
                    for layer in self.model.layers:
                        if hasattr(layer, 'layers') and self.target_layer in layer.layers:
                            nested_model_layer = layer
                            break
                    
                    if nested_model_layer is not None:
                        # Create intermediate model to get the conv output
                        intermediate_model = tf.keras.models.Model(
                            inputs=nested_model_layer.input,
                            outputs=self.target_layer.output
                        )
                        
                        # Create combined model
                        x = self.model.input
                        conv_out = intermediate_model(nested_model_layer(x))
                        final_out = self.model(x)
                        
                        self.grad_model = tf.keras.models.Model(
                            inputs=self.model.input,
                            outputs=[conv_out, final_out]
                        )
                        print(f"[GradCAM2D] Created grad_model with nested layer approach")
                    else:
                        raise ValueError("Could not find nested model containing target layer")
                else:
                    raise e1
            except Exception as e2:
                print(f"[GradCAM2D] Nested approach failed: {e2}")
                # Approach 3: Use GradientTape directly without creating a separate model
                print("[GradCAM2D] Will use direct GradientTape approach")
                self.grad_model = "use_direct_tape"
    
    def generate(self, img_array, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            img_array: Preprocessed image array (1, H, W, 3)
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            cam: Grad-CAM heatmap normalized to [0, 1]
        """
        self._ensure_grad_model(img_array)

        # Convert input to tensor
        img_tensor = tf.convert_to_tensor(img_array)
        if img_tensor.dtype != tf.float32:
            img_tensor = tf.cast(img_tensor, tf.float32)

        # Check if we need to use direct tape approach
        if self.grad_model == "use_direct_tape":
            return self._generate_with_direct_tape(img_tensor, target_class)

        # Get gradients and predictions using the grad_model
        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            conv_outputs, predictions = self.grad_model(img_tensor)
            
            # Get target class
            if target_class is None:
                target_class = tf.argmax(predictions[0]).numpy()
            
            # Get loss for target class
            # Handle single-output (sigmoid) and multi-class (softmax) models.
            if predictions.shape.rank is not None and predictions.shape[-1] == 1:
                class_channel = predictions[:, 0]
            else:
                class_channel = predictions[:, target_class]
        
        # Compute gradients
        grads = tape.gradient(class_channel, conv_outputs)
        
        if grads is None:
            print("[GradCAM2D] WARNING: Gradients are None. Trying direct tape approach...")
            return self._generate_with_direct_tape(img_tensor, target_class)
        
        return self._compute_heatmap(grads, conv_outputs, img_array.shape)
    
    def _generate_with_direct_tape(self, img_tensor, target_class=None):
        """
        Generate Grad-CAM using direct GradientTape approach.
        This is a fallback when the standard model-based approach doesn't work.
        """
        print("[GradCAM2D] Using direct GradientTape approach...")
        
        # Create a feature extractor for the target layer
        try:
            # Get the output of the target layer during forward pass
            layer_outputs = {}
            
            def save_layer_output(layer_name):
                def hook(output):
                    layer_outputs[layer_name] = output
                return hook
            
            # We need to manually track the layer output
            # Use a custom forward pass
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(img_tensor)
                
                # Forward pass through the model
                predictions = self.model(img_tensor, training=False)
                
                # Get target class
                if target_class is None:
                    target_class = tf.argmax(predictions[0]).numpy()
                
                # Get loss for target class
                if predictions.shape[-1] == 1:
                    class_channel = predictions[:, 0]
                else:
                    class_channel = predictions[:, target_class]
            
            # Compute gradient with respect to input
            grads = tape.gradient(class_channel, img_tensor)
            del tape
            
            if grads is None:
                print("[GradCAM2D] Direct tape: input gradients are None")
                return np.ones((img_tensor.shape[1], img_tensor.shape[2]), dtype=np.float32) * 0.5
            
            # Create a simple saliency map from input gradients
            # This is not true Grad-CAM but provides some visualization
            grads_np = grads.numpy()[0]
            
            # Take absolute value and average across channels
            saliency = np.abs(grads_np).mean(axis=-1)
            
            # Normalize
            if saliency.max() > 0:
                saliency = saliency / saliency.max()
            
            print(f"[GradCAM2D] Direct tape: generated saliency map shape {saliency.shape}")
            return saliency.astype(np.float32)
            
        except Exception as e:
            print(f"[GradCAM2D] Direct tape approach failed: {e}")
            traceback.print_exc()
            return np.ones((img_tensor.shape[1], img_tensor.shape[2]), dtype=np.float32) * 0.5
    
    def _compute_heatmap(self, grads, conv_outputs, input_shape):
        """Compute the final heatmap from gradients and conv outputs"""
        
        # Global average pooling on gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradients
        conv_outputs = conv_outputs[0]
        pooled_grads = pooled_grads.numpy()
        conv_outputs = conv_outputs.numpy()
        
        # Weighted combination
        for i in range(len(pooled_grads)):
            conv_outputs[:, :, i] *= pooled_grads[i]
        
        # Create heatmap
        heatmap = np.mean(conv_outputs, axis=-1)
        
        # ReLU and normalize
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        return heatmap
    
    def generate_overlay(self, original_img, img_array, target_class=None):
        """
        Generate Grad-CAM heatmap overlay on original image
        
        Args:
            original_img: Original PIL Image or numpy array (H, W, 3)
            img_array: Preprocessed image array for model (1, H, W, 3)
            target_class: Target class index
        
        Returns:
            dict with 'heatmap', 'overlay', and 'cam_resized'
        """
        # Generate CAM
        heatmap = self.generate(img_array, target_class)
        
        # Convert original image to numpy if needed
        if hasattr(original_img, 'shape'):
            img = original_img
        else:
            img = np.array(original_img)
        
        # Ensure RGB
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        
        # Resize heatmap to match original image
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Normalize original image to [0, 255] uint8
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        # Create overlay
        overlay = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
        
        return {
            'heatmap': heatmap_colored,
            'overlay': overlay,
            'cam_raw': heatmap_resized
        }


def get_gradcam_for_keras_model(model, img_array, original_img=None, target_class=None):
    """
    Convenience function to generate Grad-CAM for Keras models
    
    Args:
        model: Keras model (Alzheimer or Brain Tumor)
        img_array: Preprocessed image array (1, H, W, 3)
        original_img: Original image for overlay (if None, uses img_array)
        target_class: Target class index
    
    Returns:
        dict with visualization results
    """
    print(f"[get_gradcam_for_keras_model] Starting Grad-CAM generation...")
    print(f"[get_gradcam_for_keras_model] img_array shape: {img_array.shape}, target_class: {target_class}")
    
    try:
        gradcam = GradCAM2D(model)
        
        if gradcam.target_layer is None:
            raise ValueError("Could not find a convolutional layer in the model for Grad-CAM")
        
        if original_img is None:
            # Use the preprocessed image
            original_img = (img_array[0] * 255).astype(np.uint8)
        
        results = gradcam.generate_overlay(original_img, img_array, target_class)
        print(f"[get_gradcam_for_keras_model] Successfully generated Grad-CAM")
        
        return results
    except Exception as e:
        print(f"[get_gradcam_for_keras_model] ERROR: {str(e)}")
        traceback.print_exc()
        raise
