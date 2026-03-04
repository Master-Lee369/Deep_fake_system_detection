from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class DetectionResult(db.Model):
    __tablename__ = 'detection_results'
    
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    input_file = db.Column(db.String(255), nullable=False)
    
    # 4-class classification status
    # Expected values: 'REAL', 'FAKE_AUDIO', 'FAKE_VIDEO', 'FAKE_BOTH'
    classification_status = db.Column(db.String(50), nullable=False)
    
    # Confidence metrics for individual modalities
    audio_confidence = db.Column(db.Float, nullable=True)
    video_confidence = db.Column(db.Float, nullable=True)
    overall_confidence = db.Column(db.Float, nullable=True)

    def __repr__(self):
        return f"<DetectionResult {self.input_file} - {self.classification_status}>"
