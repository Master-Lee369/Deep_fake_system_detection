import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, MultiHeadAttention, Dropout, LayerNormalization, GlobalAveragePooling1D

class MultimodalFusionTransformer(Layer):
    """
    Multimodal Fusion Transformer (MFT) layer.
    
    This layer utilizes a cross-attention mechanism to fuse features from different modalities.
    Specifically, it configures the video features to attend to the audio features.
    
    The attention mechanism is governed by the scaled dot-product formula:
    
    $Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$
    
    Where:
      Q (Query): Video features
      K (Key): Audio features
      V (Value): Audio features
      d_k: The dimension of the keys, used for scaling to prevent vanishing gradients in the softmax.
    """
    def __init__(self, embed_dim=256, num_heads=8, ff_dim=512, dropout_rate=0.1, **kwargs):
        super(MultimodalFusionTransformer, self).__init__(**kwargs)
        self.attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim)
        ])
        
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)

    def call(self, video_features, audio_features, training=False):
        """
        Forward pass for Cross-Attention Fusion.
        
        Args:
            video_features (tf.Tensor): The queries (Q). Let shape be (batch, seq_len_v, embed_dim)
            audio_features (tf.Tensor): The keys (K) and values (V). Shape (batch, seq_len_a, embed_dim)
            training (bool): Whether the layer should behave in training mode.
            
        Returns:
            tf.Tensor: Fused representation with the same shape as video_features.
        """
        # Cross-attention: Video attends to Audio
        attn_output = self.attention(
            query=video_features, 
            value=audio_features, 
            key=audio_features, 
            training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        
        # Add & Norm
        out1 = self.layernorm1(video_features + attn_output)
        
        # Feed Forward Network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        
        # Add & Norm
        return self.layernorm2(out1 + ffn_output)


class SharedWeightAttentionFusion(Layer):
    """
    Shared Weight Attention Fusion (SWAF) layer.
    
    This layer integrates shallow textural features with deep semantic embeddings.
    By using shared weights to compute attention scores for both feature sets, it dynamically
    balances the fine-grained visual/acoustic details (shallow) with high-level conceptual
    understanding (deep).
    """
    def __init__(self, **kwargs):
        super(SharedWeightAttentionFusion, self).__init__(**kwargs)
        # Shared dense layer to compute attention logic across features
        self.shared_dense = Dense(1, activation='tanh')
        self.softmax = tf.keras.layers.Softmax(axis=1)

    def call(self, shallow_features, deep_features):
        """
        Forward pass for SWAF.
        
        Args:
            shallow_features (tf.Tensor): Early-stage features. Expected shape (batch, dim).
            deep_features (tf.Tensor): Output from the fusion block. Expected shape (batch, dim).
            
        Returns:
            tf.Tensor: Attentively fused features of shape (batch, dim).
        """
        # Expand dimensions to treat them as a sequence for attention weighting
        # shape becomes (batch, 2, dim)
        stacked_features = tf.stack([shallow_features, deep_features], axis=1)
        
        # Compute attention scores using the shared dense layer
        # shape becomes (batch, 2, 1)
        scores = self.shared_dense(stacked_features)
        
        # Normalize scores to sum to 1
        attention_weights = self.softmax(scores)
        
        # Apply attention weights and sum
        # (batch, 2, dim) * (batch, 2, 1) -> sum along axis 1 -> (batch, dim)
        fused_output = tf.reduce_sum(stacked_features * attention_weights, axis=1)
        return fused_output


class DDformerModel(tf.keras.Model):
    """
    The main DDformer classification model.
    
    Combines MultimodalFusionTransformer (MFT) and Shared Weight Attention Fusion (SWAF).
    The final output is classified into one of 4 classes.
    """
    def __init__(self, embed_dim=256, num_heads=8, num_classes=4, **kwargs):
        super(DDformerModel, self).__init__(**kwargs)
        
        # MFT to fuse Deep Video and Audio features
        self.mft = MultimodalFusionTransformer(embed_dim=embed_dim, num_heads=num_heads)
        
        # Pooling layers to collapse sequences to vectors for SWAF
        self.video_pool = GlobalAveragePooling1D()
        self.shallow_pool = GlobalAveragePooling1D()
        
        # SWAF to integrate deep MFT embeddings with shallow textural cues
        self.swaf = SharedWeightAttentionFusion()
        
        # Final classification head
        self.classifier = tf.keras.Sequential([
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])

    def call(self, inputs, training=False):
        """
        Args:
            inputs (dict): Expected to contain:
                'video_deep': video embeddings for MFT cross-attention
                'audio_deep': audio embeddings for MFT cross-attention
                'shallow': aggregated shallow textual/visual/audio features
        """
        video_deep = inputs['video_deep']
        audio_deep = inputs['audio_deep']
        shallow = inputs['shallow']
        
        # 1. Cross-Attention Fusion (MFT)
        deep_fused_sequence = self.mft(video_deep, audio_deep, training=training)
        
        # Pool to get a single vector representing the deep features
        deep_vector = self.video_pool(deep_fused_sequence)
        
        # Pool shallow features to a vector (assuming it was a sequence of textural patches)
        if len(shallow.shape) == 3:
            shallow_vector = self.shallow_pool(shallow)
        else:
            shallow_vector = shallow
            
        # 2. Shared Weight Attention Fusion (SWAF)
        final_embedding = self.swaf(shallow_vector, deep_vector)
        
        # 3. Final 4-class Softmax layer
        output = self.classifier(final_embedding, training=training)
        return output
