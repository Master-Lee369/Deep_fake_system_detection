import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, TimeDistributed

class CNNFeatureExtractor(tf.keras.Model):
    """
    CNN Feature Extractor for video frames.
    
    This module uses a pre-trained EfficientNetB0 backbone to isolate facial artifacts
    and extract spatial features from each frame of a video sequence. The output is
    formatted as (batch_size, sequence_length, feature_dim) to be compatible with a
    Transformer-based fusion layer.
    """
    def __init__(self, feature_dim=512, trainable_backbone=False):
        """
        Initializes the CNNFeatureExtractor.
        
        Args:
            feature_dim (int): The dimensionality of the final feature vectors per frame.
                               This should match the expected input dimension of the Transformer.
            trainable_backbone (bool): Whether to fine-tune the EfficientNet backbone during training.
        """
        super(CNNFeatureExtractor, self).__init__()
        
        # Load pre-trained EfficientNetB0 without the top classification layer
        self.backbone = EfficientNetB0(
            include_top=False, 
            weights='imagenet', 
            pooling=None
        )
        self.backbone.trainable = trainable_backbone
        
        # Global average pooling to reduce spatial dimensions (H, W) per frame to a 1D vector
        self.pool = GlobalAveragePooling2D()
        
        # A dense layer to project the EfficientNet features to the required dimension for the Transformer
        self.projection = Dense(feature_dim, activation='relu')
        
        # TimeDistributed wrappers to process batches of sequences of frames.
        # This handles inputs of shape (batch, frames, height, width, channels)
        self.time_distributed_backbone = TimeDistributed(self.backbone)
        self.time_distributed_pool = TimeDistributed(self.pool)
        self.time_distributed_projection = TimeDistributed(self.projection)

    def call(self, inputs, training=False):
        """
        Forward pass for the feature extractor.
        
        Args:
            inputs (tf.Tensor): A batch of video frame sequences.
                                Expected shape: (batch_size, num_frames, height, width, channels)
                                Image pixels are typically scaled to [0, 255]. EfficientNet layers 
                                include their own preprocessing (normalization).
            training (bool): Whether the model is in training mode.
            
        Returns:
            tf.Tensor: Extracted spatial features.
                       Shape: (batch_size, num_frames, feature_dim)
        """
        # 1. Extract features using EfficientNet backbone for each frame independently
        # Output shape: (batch_size, num_frames, h, w, 1280)
        x = self.time_distributed_backbone(inputs, training=training)
        
        # 2. Pool spatial dimensions
        # Output shape: (batch_size, num_frames, 1280)
        x = self.time_distributed_pool(x)
        
        # 3. Project to target feature dimension for Transformer layer
        # Output shape: (batch_size, num_frames, feature_dim)
        features = self.time_distributed_projection(x)
        
        return features
