# Multimodal Deepfake Detection System (DDformer)

DDformer is a robust deepfake detection system utilizing multimodal inputs (audio, video, image) to predict the authenticity of media.

## Project Structure

```
deep_fake/
├── README.md           # Project documentation and instructions
├── init_db.py          # Script to initialize PostgreSQL database tables
├── venv/               # Python virtual environment (dependencies)
└── (More source files to be added)
```

## Dependencies
- Flask
- SQLAlchemy
- OpenCV-Python
- Librosa
- TensorFlow
- Psycopg2

## Database Setup
Ensure PostgreSQL is installed and running. Create a database named `ddformer` or update the connection string in `init_db.py`.
Run `python init_db.py` to initialize the tables (`detection_logs`, `modality_classification`, `system_metrics`).
