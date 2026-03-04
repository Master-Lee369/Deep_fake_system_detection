import librosa
import numpy as np
import tensorflow as tf

class AudioFeatureExtractor:
    """
    Audio Feature Extractor.
    
    Converts audio waveforms into Mel-spectrograms and MFCC vectors using the librosa library.
    The outputs are concatenated, processed, and formatted to shape (batch_size, time_steps, feature_dim)
    so that they can be directly fed into a Transformer-based fusion layer.
    """
    def __init__(self, sample_rate=16000, n_mfcc=40, n_mels=128, hop_length=512, max_time_steps=None):
        """
        Initializes the AudioFeatureExtractor.
        
        Args:
            sample_rate (int): The sampling rate of the audio signals.
            n_mfcc (int): Number of Mel-frequency cepstral coefficients to extract.
            n_mels (int): Number of Mel bands to generate for the spectrogram.
            hop_length (int): Number of audio samples between successive frames.
            max_time_steps (int, optional): Fixed length for the time dimension to ensure uniform tensor shapes
                                            across a batch. If an audio clip is too short, it will be zero-padded.
                                            If too long, it will be truncated.
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.max_time_steps = max_time_steps

    def extract_features(self, waveforms):
        """
        Extracts Mel-spectrogram and MFCC features from a batch of waveforms.
        
        Args:
            waveforms (list of np.ndarray or a single 2D np.ndarray): A batch of audio waveforms.
                                                                      Each waveform should be a 1D array of floats.
            
        Returns:
            tf.Tensor: Combined audio features formatted as a sequence for Transformer models.
                       Shape: (batch_size, time_steps, feature_dim)
                       where feature_dim = n_mels + n_mfcc.
        """
        batch_features = []
        
        for y in waveforms:
            # Ensure the input is a 1D numpy array
            if not isinstance(y, np.ndarray):
                y = np.array(y)
            y = np.squeeze(y)
                
            # 1. Compute Mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, 
                sr=self.sample_rate, 
                n_mels=self.n_mels, 
                hop_length=self.hop_length
            )
            # Convert power spectrogram to log scale (decibels) to match human hearing perception
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # 2. Compute MFCCs from the Mel-spectrogram
            mfcc = librosa.feature.mfcc(
                S=mel_spec_db, 
                sr=self.sample_rate, 
                n_mfcc=self.n_mfcc
            )
            
            # Transpose matrices to have shape (time_steps, features) instead of (features, time_steps)
            mel_spec_db = mel_spec_db.T
            mfcc = mfcc.T
            
            # 3. Concatenate Mel-spectrogram and MFCCs along the feature dimension
            # Final feature dimension will be (n_mels + n_mfcc)
            combined_features = np.concatenate([mel_spec_db, mfcc], axis=-1)
            
            # 4. Standardize temporal dimension length if max_time_steps is specified
            if self.max_time_steps is not None:
                current_time_steps = combined_features.shape[0]
                if current_time_steps < self.max_time_steps:
                    # Pad with zeros at the end of the time step axis
                    pad_width = self.max_time_steps - current_time_steps
                    combined_features = np.pad(
                        combined_features, 
                        pad_width=((0, pad_width), (0, 0)), 
                        mode='constant'
                    )
                else:
                    # Truncate strictly to max_time_steps
                    combined_features = combined_features[:self.max_time_steps, :]
                    
            batch_features.append(combined_features)
            
        # Convert the Python list to a single numpy array, then to a tf.Tensor
        # Expecting shape: (batch_size, time_steps, feature_dim)
        batch_features = np.array(batch_features)
        tensor_features = tf.convert_to_tensor(batch_features, dtype=tf.float32)
        
        return tensor_features
