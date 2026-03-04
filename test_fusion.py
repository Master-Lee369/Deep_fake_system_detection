import tensorflow as tf
from models.fusion import MultimodalFusionTransformer, SharedWeightAttentionFusion, DDformerModel

def test_ddformer_fusion():
    print("--- Testing DDformer Fusion Module ---")
    batch_size = 2
    video_seq_len = 5
    audio_seq_len = 20
    embed_dim = 256
    
    # Mock inputs
    video_features = tf.random.normal((batch_size, video_seq_len, embed_dim))
    audio_features = tf.random.normal((batch_size, audio_seq_len, embed_dim))
    shallow_features = tf.random.normal((batch_size, video_seq_len, embed_dim))
    
    print("Testing MFT (Multimodal Fusion Transformer)...")
    mft = MultimodalFusionTransformer(embed_dim=embed_dim)
    mft_out = mft(video_features, audio_features)
    print(f"MFT Out Shape: {mft_out.shape} (Expected: {(batch_size, video_seq_len, embed_dim)})")
    
    print("\nTesting SWAF (Shared Weight Attention Fusion)...")
    swaf = SharedWeightAttentionFusion()
    # pooling for SWAF input
    deep_pool = tf.reduce_mean(mft_out, axis=1)
    shallow_pool = tf.reduce_mean(shallow_features, axis=1)
    
    swaf_out = swaf(shallow_pool, deep_pool)
    print(f"SWAF Out Shape: {swaf_out.shape} (Expected: {(batch_size, embed_dim)})")
    
    print("\nTesting full DDformerModel integration...")
    model = DDformerModel(embed_dim=embed_dim, num_classes=4)
    out = model({'video_deep': video_features, 'audio_deep': audio_features, 'shallow': shallow_features})
    print(f"Final Output Shape: {out.shape} (Expected: {(batch_size, 4)})")
    
    if out.shape == (batch_size, 4):
         print("\n✅ DDformer fusion module tests passed successfully!")
    else:
         print("\n❌ Output shape mismatch!")

if __name__ == "__main__":
    test_ddformer_fusion()
