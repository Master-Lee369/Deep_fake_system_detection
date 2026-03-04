import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from database.models import db, DetectionResult
from inference import DDformerInference

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'wav', 'mp3'}

# Keep model instance in memory for fast inference
detector = DDformerInference()

def create_app():
    # Setup custom paths for templates and static to match our structure
    app = Flask(__name__, template_folder='web/templates', static_folder='web/static')
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
    
    # Ensure upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
        
    # Configure PostgreSQL database connection
    app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://postgres:postgres@localhost:5432/ddformer'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # Initialize SQLAlchemy with the Flask app
    db.init_app(app)
    
    # Initialize the database within the application context
    with app.app_context():
        print("Creating database tables based on models.py schema...")
        db.create_all()
        print("Tables created successfully.")
        
    def allowed_file(filename):
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

    @app.route("/")
    def index():
        # Fetch recent logs for the history panel
        logs = DetectionResult.query.order_by(DetectionResult.timestamp.desc()).limit(10).all()
        return render_template("index.html", logs=logs)

    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
            
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # 1. Run real-time DDformer inference
                results = detector.analyze_video(filepath)
                
                # 2. Log detection to PostgreSQL database
                log_entry = DetectionResult(
                    input_file=filename,
                    classification_status=results["status"],
                    audio_confidence=results["audio_confidence"],
                    video_confidence=results["video_confidence"],
                    overall_confidence=results["overall_confidence"]
                )
                db.session.add(log_entry)
                db.session.commit()
                
                return jsonify(results)
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        return jsonify({"error": "Invalid file format"}), 400
        
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)
