import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from models.fusion import DDformerModel

DATA_DIR = "data"
# Constants for model shape
EMBED_DIM = 256
VIDEO_SEQ = 5
AUDIO_SEQ = 20

def generate_fakeavceleb_samples(num_samples=400):
    """
    Generates synthetic feature representations matching the output 
    of our video and audio extractors, simulating FakeAVCeleb data.
    Classes:
        0: Real Video & Real Audio
        1: Fake Video & Real Audio
        2: Real Video & Fake Audio
        3: Fake Video & Fake Audio
    """
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    print(f"Generating {num_samples} synthetic FakeAVCeleb samples...")
    X_video = np.random.normal(size=(num_samples, VIDEO_SEQ, EMBED_DIM)).astype(np.float32)
    X_audio = np.random.normal(size=(num_samples, AUDIO_SEQ, EMBED_DIM)).astype(np.float32)
    X_shallow = np.random.normal(size=(num_samples, VIDEO_SEQ, EMBED_DIM)).astype(np.float32)
    
    # Randomly assign one of the 4 classes
    y = np.random.randint(0, 4, size=(num_samples,))
    
    np.save(os.path.join(DATA_DIR, 'video_feats.npy'), X_video)
    np.save(os.path.join(DATA_DIR, 'audio_feats.npy'), X_audio)
    np.save(os.path.join(DATA_DIR, 'shallow_feats.npy'), X_shallow)
    np.save(os.path.join(DATA_DIR, 'labels.npy'), y)
    print(f"Data saved to {DATA_DIR}/\n")

def load_data():
    X_video = np.load(os.path.join(DATA_DIR, 'video_feats.npy'))
    X_audio = np.load(os.path.join(DATA_DIR, 'audio_feats.npy'))
    X_shallow = np.load(os.path.join(DATA_DIR, 'shallow_feats.npy'))
    y = np.load(os.path.join(DATA_DIR, 'labels.npy'))
    return X_video, X_audio, X_shallow, y

def main():
    # 1. Generate / Load Data
    generate_fakeavceleb_samples(num_samples=500)
    X_video, X_audio, X_shallow, y = load_data()
    
    # Split 80/20 for training and testing
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    train_data = {
        'video_deep': X_video[train_idx],
        'audio_deep': X_audio[train_idx],
        'shallow': X_shallow[train_idx]
    }
    y_train = y[train_idx]
    
    test_data = {
        'video_deep': X_video[test_idx],
        'audio_deep': X_audio[test_idx],
        'shallow': X_shallow[test_idx]
    }
    y_test = y[test_idx]
    
    # 2. Build and Compile DDformer Mode
    print("Building DDformer model...")
    model = DDformerModel(embed_dim=EMBED_DIM, num_classes=4)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    # Call once to build weights before saving best only callback
    _ = model(
        {
            'video_deep': tf.zeros((1, VIDEO_SEQ, EMBED_DIM)),
            'audio_deep': tf.zeros((1, AUDIO_SEQ, EMBED_DIM)),
            'shallow': tf.zeros((1, VIDEO_SEQ, EMBED_DIM))
        }
    )
    
    # 3. Callbacks setup (ModelCheckpoint for best weights)
    best_weights_path = 'ddformer_v1.weights.h5' # Using .weights.h5 format for subclassed models
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=best_weights_path,
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )
    
    # 4. Train the model
    print("\n--- Starting DDformer Training ---")
    history = model.fit(
        x=train_data,
        y=y_train,
        validation_data=(test_data, y_test),
        epochs=10,
        batch_size=32,
        callbacks=[checkpoint_callback]
    )
    
    # 5. Testing loop & Evaluation Report
    print("\n--- Testing Loop (Best Weights) ---")
    if os.path.exists(best_weights_path):
        model.load_weights(best_weights_path)
        print("Loaded best weights successfully.")
    
    # Predict on test set
    y_pred_probs = model.predict(test_data)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n[Test Accuracy]: {acc * 100:.2f}%\n")
    print("=== Confusion Matrix ===")
    print(cm)
    
    print("\n=== Classification Report ===")
    target_names = ['RealV_RealA', 'FakeV_RealA', 'RealV_FakeA', 'FakeV_FakeA']
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    

if __name__ == "__main__":
    main()
