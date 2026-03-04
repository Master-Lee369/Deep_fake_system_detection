import numpy as np
import tensorflow as tf
from features.video_extractor import CNNFeatureExtractor
from features.audio_extractor import AudioFeatureExtractor

def test_video_extractor():
    print("--- Testing CNNFeatureExtractor ---")
    # Batch of 2 sequences, 5 frames each, 224x224 RGB images
    # Using 5 frames to speed up the test
    batch_size = 2
    num_frames = 5
    feature_dim = 256
    
    print(f"Generating dummy video batch of shape {(batch_size, num_frames, 224, 224, 3)}...")
    dummy_video = tf.random.uniform((batch_size, num_frames, 224, 224, 3), minval=0, maxval=255)
    
    print(f"Initializing CNNFeatureExtractor with feature_dim={feature_dim}...")
    extractor = CNNFeatureExtractor(feature_dim=feature_dim)
    
    print("Extracting features (this might take a few seconds due to EfficientNet initialization)...")
    features = extractor(dummy_video)
    
    expected_shape = (batch_size, num_frames, feature_dim)
    print(f"Output shape expected: {expected_shape}")
    print(f"Output shape got:      {tuple(features.shape)}")
    
    if tuple(features.shape) == expected_shape:
        print("✅ CNNFeatureExtractor test passed!\n")
    else:
        print("❌ CNNFeatureExtractor test failed!\n")

def test_audio_extractor():
    print("--- Testing AudioFeatureExtractor ---")
    sample_rate = 16000
    n_mels = 128
    n_mfcc = 40
    feature_dim = n_mels + n_mfcc # 168
    max_time_steps = 100
    
    print(f"Generating dummy audio waveforms (different lengths to test padding/truncation)...")
    # Batch of 2: one 1-second clip, one 2-second clip
    dummy_audio_1 = np.random.randn(sample_rate * 1) # 1 second
    dummy_audio_2 = np.random.randn(sample_rate * 2) # 2 seconds
    waveforms = [dummy_audio_1, dummy_audio_2]
    
    print(f"Initializing AudioFeatureExtractor...")
    extractor = AudioFeatureExtractor(
        sample_rate=sample_rate, 
        n_mfcc=n_mfcc, 
        n_mels=n_mels, 
        max_time_steps=max_time_steps
    )
    
    print("Extracting features...")
    features = extractor.extract_features(waveforms)
    
    expected_shape = (2, max_time_steps, feature_dim)
    print(f"Output shape expected: {expected_shape}")
    print(f"Output shape got:      {tuple(features.shape)}")
    
    if tuple(features.shape) == expected_shape:
        print("✅ AudioFeatureExtractor test passed!\n")
    else:
        print("❌ AudioFeatureExtractor test failed!\n")

if __name__ == "__main__":
    # Ensure memory growth is set to avoid TF taking all VRAM randomly
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            for dev in physical_devices:
                tf.config.experimental.set_memory_growth(dev, True)
        except RuntimeError as e:
            print(e)
            
    test_video_extractor()
    test_audio_extractor()
