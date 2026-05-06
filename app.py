from flask import Flask, request, jsonify, render_template_string, redirect, url_for
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, date, timedelta
import joblib
import pandas as pd
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pest_detector import PestDetector
import json
from weather_service import OpenWeatherService

# Initialize with your API key
WEATHER_API_KEY = "39bbc0850e031ffb8960280c172522d2"
weather_service = OpenWeatherService(WEATHER_API_KEY)

app = Flask(__name__)
app.secret_key = 'your_super_secret_key'  # Needed for Flask-Login sessions
CORS(app)

# Add this after app initialization
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///crop_tracker.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = "Please log in to access this page."

# ============================================
# DATABASE MODELS
# ============================================

class CropSession(db.Model):
    """A single crop growing session (one planting to harvest)"""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    crop_type = db.Column(db.String(50), nullable=False)
    soil_type = db.Column(db.String(50), nullable=False)
    sowing_date = db.Column(db.Date, nullable=False)
    expected_harvest_date = db.Column(db.Date)
    current_day = db.Column(db.Integer, default=1)
    current_stage = db.Column(db.String(50))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)
    
    # Relationships
    daily_entries = db.relationship('DailyProgress', backref='session', lazy=True, cascade='all, delete-orphan')
    
    def get_crop_duration(self):
        """Get total days for this crop from sowing to harvest"""
        durations = {
            'Wheat': 120, 'Rice': 140, 'Maize': 110,
            'Cotton': 180, 'Potato': 90, 'Sugarcane': 365,
            'Tomato': 85
        }
        return durations.get(self.crop_type, 120)
    
    def get_growth_stage(self, day):
        """Determine growth stage based on day number"""
        stages = {
            'Wheat': [
                (1, 7, 'Germination'),
                (8, 30, 'Seedling'),
                (31, 50, 'Tillering'),
                (51, 70, 'Stem Elongation'),
                (71, 85, 'Heading'),
                (86, 100, 'Flowering'),
                (101, 120, 'Grain Filling'),
                (121, 130, 'Ripening')
            ],
            'Rice': [
                (1, 10, 'Germination'),
                (11, 30, 'Seedling'),
                (31, 50, 'Tillering'),
                (51, 70, 'Stem Elongation'),
                (71, 85, 'Panicle Initiation'),
                (86, 100, 'Heading'),
                (101, 120, 'Flowering'),
                (121, 140, 'Grain Filling')
            ],
            'Maize': [
                (1, 7, 'Germination'),
                (8, 25, 'Seedling'),
                (26, 45, 'Vegetative'),
                (46, 60, 'Tasseling'),
                (61, 75, 'Silking'),
                (76, 95, 'Grain Fill'),
                (96, 110, 'Maturity')
            ],
            'Cotton': [
                (1, 10, 'Germination'),
                (11, 35, 'Seedling'),
                (36, 60, 'Vegetative'),
                (61, 85, 'Square Formation'),
                (86, 110, 'Flowering'),
                (111, 140, 'Boll Development'),
                (141, 180, 'Boll Opening')
            ],
            'Potato': [
                (1, 15, 'Sprouting'),
                (16, 35, 'Vegetative'),
                (36, 55, 'Tuber Initiation'),
                (56, 75, 'Tuber Bulking'),
                (76, 90, 'Maturation')
            ],
            'Sugarcane': [
                (1, 30, 'Germination'),
                (31, 90, 'Tillering'),
                (91, 180, 'Grand Growth'),
                (181, 300, 'Maturation'),
                (301, 365, 'Ripening')
            ],
            'Tomato': [
                (1, 10, 'Germination'),
                (11, 25, 'Seedling'),
                (26, 45, 'Vegetative'),
                (46, 60, 'Flowering'),
                (61, 75, 'Fruit Set'),
                (76, 85, 'Ripening')
            ]
        }
        
        crop_stages = stages.get(self.crop_type, stages['Wheat'])
        for start, end, stage in crop_stages:
            if start <= day <= end:
                return stage
        return 'Harvest Ready'
    
    def get_stage_progress(self):
        """Calculate progress percentage in current stage"""
        total_days = self.get_crop_duration()
        return round((self.current_day / total_days) * 100, 1)


class DailyProgress(db.Model):
    """Daily tasks and progress for a crop session"""
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('crop_session.id'), nullable=False)
    day_number = db.Column(db.Integer, nullable=False)
    date = db.Column(db.Date, nullable=False)
    
    # Tasks status
    tasks_completed = db.Column(db.Text, default='[]')  # JSON list of completed tasks
    notes = db.Column(db.Text, default='')
    
    # Measurements
    plant_height_cm = db.Column(db.Float, nullable=True)
    soil_moisture_percent = db.Column(db.Float, nullable=True)
    leaf_count = db.Column(db.Integer, nullable=True)
    
    # Weather on this day
    temperature = db.Column(db.Float, nullable=True)
    rainfall_mm = db.Column(db.Float, nullable=True)
    
    # Observations
    pest_detected = db.Column(db.String(200), default='')
    disease_detected = db.Column(db.String(200), default='')
    overall_health = db.Column(db.String(20), default='Good')  # Excellent, Good, Fair, Poor
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def get_tasks_list(self):
        return json.loads(self.tasks_completed) if self.tasks_completed else []
    
    def add_task(self, task):
        tasks = self.get_tasks_list()
        tasks.append(task)
        self.tasks_completed = json.dumps(tasks)

# ============================================
# USER MODEL (Add this to your existing models)
# ============================================

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    full_name = db.Column(db.String(100), nullable=True)
    phone = db.Column(db.String(20), nullable=True)
    village = db.Column(db.String(100), nullable=True)
    district = db.Column(db.String(100), nullable=True)
    state = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)
    
    # Relationships
    crop_sessions = db.relationship('CropSession', backref='farmer', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def get_id(self):
        return str(self.id)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create tables (run once)
with app.app_context():
    db.create_all()
    print("✅ Database tables created")

# ============================================
# LOAD FERTILIZER & IRRIGATION MODELS
# ============================================

print("Loading fertilizer and irrigation models...")
try:
    fertilizer_model = joblib.load('fertilizer_recommender_model.pkl')
    fertilizer_encoders = joblib.load('label_encoders.pkl')
    irrigation_model = joblib.load('irrigation_model.pkl')
    yield_model = joblib.load('yield_model.pkl')
    print("✅ Fertilizer & irrigation models loaded!")
except Exception as e:
    print(f"⚠️ Error loading models: {e}")
    fertilizer_model = None
    fertilizer_encoders = {}
    irrigation_model = None
    yield_model = None

# ============================================
# LOAD DISEASE DETECTION MODEL
# ============================================

print("Loading disease detection model...")

class DiseasePredictor:
    def __init__(self, model_path='best_disease_model.pth', 
                 class_names_path='class_names.json'):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {self.device}")
        
        # Check if model exists
        if not os.path.exists(model_path):
            print(f"   ⚠️ Model not found at {model_path}")
            print(f"   Disease detection will be disabled")
            self.model = None
            self.class_names = []
            return
        
        # Load class names
        try:
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
        except:
            # If class_names.json doesn't exist, use a placeholder
            self.class_names = ['Disease', 'Pest', 'Healthy']
        
        # Build model (must match training architecture)
        try:
            model = models.resnet50(weights=None)
            num_classes = len(self.class_names)
            model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(model.fc.in_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
            
            # Load weights
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model = model.to(self.device)
            model.eval()
            self.model = model
            
            # Define transforms
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
            
            print(f"   ✅ Disease model loaded with {num_classes} classes")
        except Exception as e:
            print(f"   ⚠️ Error loading disease model: {e}")
            self.model = None
    
    def predict(self, image_path):
        """Predict disease or pest from image"""
        if self.model is None:
            return {
                'disease': 'Model not available',
                'confidence': 0,
                'treatment': 'Please train the disease detection model first',
                'is_healthy': False
            }
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            class_name = self.class_names[predicted.item()]
            confidence_score = confidence.item() * 100
            
            # Check if healthy
            is_healthy = 'healthy' in class_name.lower()
            
            # Get treatment
            treatment = self._get_treatment(class_name)
            
            return {
                'disease': class_name,
                'confidence': confidence_score,
                'treatment': treatment,
                'is_healthy': is_healthy
            }
        except Exception as e:
            return {
                'disease': f'Error: {str(e)}',
                'confidence': 0,
                'treatment': 'Please try again with a clearer image',
                'is_healthy': False
            }
    
    def _get_treatment(self, disease_name):
        """Get treatment recommendation"""
        name_lower = disease_name.lower()
        
        if 'healthy' in name_lower:
            return "✅ Plant appears healthy. Continue regular care."
        elif 'blight' in name_lower:
            return "Apply copper-based fungicide. Remove infected leaves."
        elif 'spot' in name_lower:
            return "Use bactericide. Remove affected leaves. Avoid overhead watering."
        elif 'mildew' in name_lower:
            return "Apply sulfur or neem oil. Increase air circulation."
        elif 'mite' in name_lower:
            return "Use insecticidal soap or neem oil. Increase humidity."
        elif 'aphid' in name_lower:
            return "Spray with water. Apply neem oil. Introduce ladybugs."
        elif 'whitefly' in name_lower:
            return "Use yellow sticky traps. Apply neem oil."
        else:
            return "Consult local agricultural expert for treatment."

# Initialize disease predictor
predictor = DiseasePredictor()

# Initialize pest detector
try:
    print("Loading pest detection model...")
    pest_detector = PestDetector(
        model_path='models/best_pest_model.pth',
        class_names_path='models/pest_class_names.json'
    )
except Exception as e:
    print(f"⚠️ Error loading pest model: {e}")
    pest_detector = None

# ============================================
# HTML TEMPLATE (Your existing form)
# ============================================

HTML_FORM = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Crop Advisory - AI Farming Assistant</title>
    
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    
    <style>
        :root {
            --primary: #2e7d32;
            --primary-dark: #1b5e20;
            --primary-light: #4caf50;
            --secondary: #ff9800;
            --info: #2196f3;
            --danger: #f44336;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            background: #f0f4f0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        .navbar-custom {
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            padding: 12px 0;
        }
        
        .section-card {
            background: white;
            border-radius: 20px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            transition: transform 0.3s;
        }
        
        .section-card:hover {
            transform: translateY(-3px);
        }
        
        .section-title {
            font-size: 20px;
            font-weight: 600;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid var(--primary);
            display: inline-block;
        }
        
        /* Weather Styles */
        .weather-main-card {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            border-radius: 20px;
            padding: 20px;
            color: white;
        }
        
        .forecast-card {
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 12px;
            text-align: center;
            transition: all 0.3s;
        }
        
        .forecast-card:hover {
            background: rgba(255,255,255,0.2);
            transform: translateY(-5px);
        }
        
        /* Task Items */
        .task-item {
            background: #f8f9fa;
            border-radius: 12px;
            padding: 12px 15px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        
        .task-checkbox {
            width: 20px;
            height: 20px;
            cursor: pointer;
        }
        
        .priority-badge {
            font-size: 10px;
            padding: 3px 8px;
            border-radius: 12px;
            color: white;
        }
        
        .priority-critical { background: var(--danger); }
        .priority-high { background: var(--secondary); }
        .priority-medium { background: var(--primary-light); }
        
        .progress-container {
            background: #e0e0e0;
            border-radius: 10px;
            height: 8px;
            overflow: hidden;
        }
        
        .progress-fill {
            background: linear-gradient(90deg, var(--primary), var(--primary-light));
            height: 100%;
            transition: width 0.5s ease;
        }
        
        .btn-custom {
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 10px;
            transition: all 0.3s;
        }
        
        .btn-custom:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(46,125,50,0.4);
        }
        
        .info-card {
            background: #e8f5e9;
            border-radius: 15px;
            padding: 15px;
            margin-top: 15px;
            border-left: 4px solid var(--primary);
        }
        
        .detail-card {
            background: white;
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 10px;
            border: 1px solid #e0e0e0;
        }
        
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.7);
            z-index: 9999;
            display: none;
            justify-content: center;
            align-items: center;
        }
        
        .loading-overlay.show {
            display: flex;
        }
        
        @media (max-width: 768px) {
            .section-card { padding: 15px; }
            .forecast-card { margin-bottom: 10px; }
        }
        
        .location-badge {
            background: rgba(255,255,255,0.2);
            border-radius: 50px;
            padding: 5px 12px;
            font-size: 14px;
        }
    </style>
</head>
<body>

<div id="loadingOverlay" class="loading-overlay">
    <div class="spinner-border text-light" style="width: 60px; height: 60px;" role="status">
        <span class="visually-hidden">Loading...</span>
    </div>
</div>

<!-- Navbar -->
<nav class="navbar-custom">
    <div class="container">
        <div class="d-flex justify-content-between align-items-center w-100 flex-wrap">
            <div>
                <i class="fas fa-seedling fa-2x text-white me-2"></i>
                <span class="text-white fs-4 fw-bold">Smart Crop Advisory</span>
                <span class="badge bg-warning text-dark ms-2">AI Powered</span>
            </div>
            <div class="d-flex align-items-center">
                <!-- Weather Widget in Navbar -->
                <div class="d-flex align-items-center me-3 px-3 py-1 rounded" style="background: rgba(255,255,255,0.2);">
                    <div id="navWeatherWidget" class="d-flex align-items-center" style="cursor: pointer;" onclick="document.getElementById('weatherDisplay').scrollIntoView({behavior: 'smooth'})" title="Current Weather">
                        <span id="navWeatherIcon" class="me-2"><i class="fas fa-spinner fa-spin text-white"></i></span>
                        <span id="navWeatherTemp" class="text-white fw-bold me-2">Detecting...</span>
                    </div>
                    <div class="border-start border-light ps-2 ms-1" style="cursor: pointer;" onclick="changeLocation()" title="Change Location">
                        <i class="fas fa-map-marker-alt text-white"></i>
                    </div>
                </div>
                
                <div class="text-white">
                    <i class="fas fa-user-circle fa-lg me-1"></i>
                    <a href="/profile" class="text-white text-decoration-none me-3">Profile</a>
                    <a href="/logout" class="text-white text-decoration-none">Logout</a>
                </div>
            </div>
        </div>
    </div>
</nav>

<div class="container mt-4">
    <!-- ============================================ -->
    <!-- SECTION 1: 5-DAY WEATHER FORECAST (Auto-detects) -->
    <!-- ============================================ -->
    <div class="section-card">
        <div class="d-flex justify-content-between align-items-center flex-wrap">
            <h5 class="section-title">
                <i class="fas fa-cloud-sun me-2"></i>🌤️ 5-Day Weather Forecast
            </h5>
            <div>
                <span id="weatherLocation" class="location-badge text-white me-2">
                    <i class="fas fa-map-marker-alt"></i> <span id="locationName">Detecting...</span>
                </span>
                <button class="btn btn-sm btn-outline-light" onclick="refreshWeather()">
                    <i class="fas fa-sync-alt"></i> Refresh
                </button>
            </div>
        </div>
        <div id="weatherDisplay">
            <div class="text-center py-4">
                <div class="spinner-border text-success" role="status"></div>
                <p class="mt-2">Detecting your location...</p>
            </div>
        </div>
    </div>
    
    <!-- ============================================ -->
    <!-- SECTION 2: CROP GROWTH TRACKER -->
    <!-- ============================================ -->
    <div class="section-card">
        <h5 class="section-title">
            <i class="fas fa-chart-line me-2"></i>🌱 Crop Growth Tracker
        </h5>
        
        <div id="noSessionView">
            <div class="text-center py-4">
                <i class="fas fa-seedling fa-3x text-muted mb-2"></i>
                <p class="mb-2">No active crop session</p>
                <button class="btn btn-custom" onclick="document.getElementById('newCropSection').scrollIntoView({behavior: 'smooth'})">
                    <i class="fas fa-plus me-2"></i>Start New Crop
                </button>
            </div>
        </div>
        
        <div id="activeSessionView" style="display: none;">
            <div id="statusMessage"></div>
            <div id="growthStatus"></div>
            
            <div class="row mt-3">
                <div class="col-md-7">
                    <h6><i class="fas fa-tasks me-2"></i>Today's Tasks</h6>
                    <div id="dailyTasks"></div>
                </div>
                <div class="col-md-5">
                    <h6><i class="fas fa-chart-simple me-2"></i>Progress Stats</h6>
                    <div id="quickStats"></div>
                </div>
            </div>
            
            <div class="mt-3">
                <label class="form-label"><i class="fas fa-pen me-2"></i>Daily Notes</label>
                <textarea id="dailyNotes" class="form-control" rows="2" placeholder="Add notes about today's observations..."></textarea>
            </div>
            
            <div class="d-flex gap-2 mt-3">
                <button id="completeDayBtn" class="btn btn-custom flex-grow-1">
                    <i class="fas fa-check-circle me-2"></i>Complete Day
                </button>
                <button id="harvestBtn" class="btn btn-outline-danger">
                    <i class="fas fa-tractor me-2"></i>Harvest
                </button>
            </div>
        </div>
    </div>
    
    <!-- ============================================ -->
    <!-- SECTION 3: START NEW CROP -->
    <!-- ============================================ -->
    <div class="section-card" id="newCropSection">
        <h5 class="section-title">
            <i class="fas fa-plus-circle me-2"></i>➕ Start New Crop
        </h5>
        <form id="advisoryForm">
            <div class="row">
                <div class="col-md-4 mb-3">
                    <label class="form-label"><i class="fas fa-seedling"></i> Crop Type</label>
                    <select class="form-select" name="Crop_Type" required>
                        <option value="Wheat">🌾 Wheat</option>
                        <option value="Rice">🍚 Rice</option>
                        <option value="Maize">🌽 Maize</option>
                        <option value="Cotton">🪡 Cotton</option>
                        <option value="Potato">🥔 Potato</option>
                        <option value="Sugarcane">🎋 Sugarcane</option>
                        <option value="Tomato">🍅 Tomato</option>
                    </select>
                </div>
                <div class="col-md-4 mb-3">
                    <label class="form-label"><i class="fas fa-globe"></i> Soil Type</label>
                    <select class="form-select" name="Soil_Type" required>
                        <option value="Loamy">🌱 Loamy</option>
                        <option value="Clay">🏺 Clay</option>
                        <option value="Sandy">🏜️ Sandy</option>
                        <option value="Silt">💧 Silt</option>
                    </select>
                </div>
                <div class="col-md-4 mb-3">
                    <label class="form-label"><i class="fas fa-calendar"></i> Sowing Date</label>
                    <input type="date" class="form-control" id="sowingDate" name="sowing_date">
                </div>
            </div>
            <button type="submit" class="btn btn-custom">
                <i class="fas fa-play me-2"></i>Start Growing
            </button>
        </form>
    </div>
    
   <!-- ============================================ -->
<!-- SECTION 4: FERTILIZER RECOMMENDATION (Fixed) -->
<!-- ============================================ -->
<div class="section-card">
    <h5 class="section-title">
        <i class="fas fa-flask me-2"></i>🧪 Fertilizer Recommendation
    </h5>
    <div class="row">
        <div class="col-md-5">
            <label class="form-label">Crop Type</label>
            <select id="fertCrop" class="form-select">
                <option value="Wheat">🌾 Wheat</option>
                <option value="Rice">🍚 Rice</option>
                <option value="Maize">🌽 Maize</option>
                <option value="Cotton">🪡 Cotton</option>
                <option value="Potato">🥔 Potato</option>
                <option value="Sugarcane">🎋 Sugarcane</option>
                <option value="Tomato">🍅 Tomato</option>
            </select>
        </div>
        <div class="col-md-5">
            <label class="form-label">Soil Type</label>
            <select id="fertSoil" class="form-select">
                <option value="Loamy">🌱 Loamy</option>
                <option value="Clay">🏺 Clay</option>
                <option value="Sandy">🏜️ Sandy</option>
                <option value="Silt">💧 Silt</option>
            </select>
        </div>
        <div class="col-md-2 d-flex align-items-end">
            <button class="btn btn-custom w-100" onclick="getDetailedFertilizerRecommendation()">
                <i class="fas fa-flask me-1"></i> Get
            </button>
        </div>
    </div>
    <div id="fertilizerResult" class="mt-3"></div>
</div>

<!-- ============================================ -->
<!-- SECTION 5: IRRIGATION ADVICE (Fixed) -->
<!-- ============================================ -->
<div class="section-card">
    <h5 class="section-title">
        <i class="fas fa-tint me-2"></i>💧 Irrigation Advice
    </h5>
    <div class="row">
        <div class="col-md-5">
            <label class="form-label">Crop Type</label>
            <select id="irrCrop" class="form-select">
                <option value="Wheat">🌾 Wheat</option>
                <option value="Rice">🍚 Rice</option>
                <option value="Maize">🌽 Maize</option>
                <option value="Cotton">🪡 Cotton</option>
                <option value="Potato">🥔 Potato</option>
                <option value="Sugarcane">🎋 Sugarcane</option>
                <option value="Tomato">🍅 Tomato</option>
            </select>
        </div>
        <div class="col-md-5">
            <label class="form-label">Soil Type</label>
            <select id="irrSoil" class="form-select">
                <option value="Loamy">🌱 Loamy</option>
                <option value="Clay">🏺 Clay</option>
                <option value="Sandy">🏜️ Sandy</option>
                <option value="Silt">💧 Silt</option>
            </select>
        </div>
        <div class="col-md-2 d-flex align-items-end">
            <button class="btn btn-custom w-100" onclick="getDetailedIrrigationAdvice()">
                <i class="fas fa-tint me-1"></i> Get
            </button>
        </div>
    </div>
    <div id="irrigationResult" class="mt-3"></div>
</div>
    
    <!-- ============================================ -->
    <!-- SECTION 6: PEST & DISEASE DETECTION -->
    <!-- ============================================ -->
    <div class="row">
        <div class="col-md-6">
            <div class="section-card">
                <h5 class="section-title">
                    <i class="fas fa-bug me-2"></i>🐛 Pest Detection
                </h5>
                <div class="text-center">
                    <i class="fas fa-camera fa-3x text-muted mb-3"></i>
                    <p class="mb-2">Upload a photo of the affected plant</p>
                    <input type="file" id="pestImage" class="form-control mb-3" accept="image/*">
                    <button class="btn btn-custom w-100" onclick="detectPest()">
                        <i class="fas fa-search me-2"></i>Detect Pest
                    </button>
                    <div id="pestResult" class="mt-3"></div>
                </div>
            </div>
        </div>
       <div class="col-md-6">
    <div class="section-card">
        <h5 class="section-title">
            <i class="fas fa-leaf me-2"></i>🦠 Disease Detection
        </h5>
        <div class="text-center">
            <i class="fas fa-camera fa-3x text-muted mb-3"></i>
            <p class="mb-2">Upload a photo of the affected leaf</p>
            <input type="file" id="diseaseImage" class="form-control mb-3" accept="image/*">
            <button class="btn btn-custom w-100" onclick="detectDisease()">
                <i class="fas fa-search me-2"></i>Detect Disease
            </button>
            <div id="diseaseResult" class="mt-3"></div>
        </div>
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
<script>
    // ============================================
    // GLOBAL VARIABLES
    // ============================================
    let currentSessionId = null;
    let currentLat = null;
    let currentLon = null;
    
    // ============================================
    // AUTO-DETECT LOCATION & 5-DAY WEATHER
    // ============================================
    
    document.addEventListener('DOMContentLoaded', function() {
        detectMyLocation();
        loadUserSessions();
        // Auto-refresh weather every 30 minutes
        setInterval(refreshWeather, 1800000);
    });
    
    function detectMyLocation() {
        showLoading(true);
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                (position) => {
                    currentLat = position.coords.latitude;
                    currentLon = position.coords.longitude;
                    getWeatherByCoords(currentLat, currentLon);
                },
                () => getLocationByIP()
            );
        } else {
            getLocationByIP();
        }
    }
    
    async function getLocationByIP() {
        try {
            const response = await fetch('https://ipapi.co/json/');
            const data = await response.json();
            currentLat = data.latitude;
            currentLon = data.longitude;
            document.getElementById('locationName').innerText = data.city + ', ' + data.country_code;
            await getWeatherByCoords(currentLat, currentLon);
        } catch (error) {
            document.getElementById('locationName').innerText = 'Location detected';
            // Default to approximate location (India)
            currentLat = 20.5937;
            currentLon = 78.9629;
            await getWeatherByCoords(currentLat, currentLon);
        }
    }
    
    async function getWeatherByCity(cityName) {
        showLoading(true);
        try {
            const response = await fetch('/weather/forecast', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ location: cityName, days: 5 })
            });
            const data = await response.json();
            if (data.success) {
                if (data.lat && data.lon) {
                    currentLat = data.lat;
                    currentLon = data.lon;
                }
                document.getElementById('locationName').innerText = data.location || cityName;
                updateWeatherDisplay(data);
            } else {
                alert(data.error || "Could not find location");
            }
            showLoading(false);
        } catch (error) {
            console.error("Weather error:", error);
            showLoading(false);
            alert("Unable to fetch weather for this location.");
        }
    }
    
    function changeLocation() {
        const city = prompt("Enter city name (e.g., Mumbai, London):");
        if (city && city.trim() !== "") {
            getWeatherByCity(city.trim());
        }
    }
    
    async function getWeatherByCoords(lat, lon) {
        try {
            const response = await fetch('/weather/forecast', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ lat: lat, lon: lon, days: 5 })
            });
            const data = await response.json();
            if (data.success) {
                document.getElementById('locationName').innerText = data.location || 'Your Location';
                updateWeatherDisplay(data);
            }
            showLoading(false);
        } catch (error) {
            console.error("Weather error:", error);
            showLoading(false);
            document.getElementById('weatherDisplay').innerHTML = `
                <div class="alert alert-warning">
                    <i class="fas fa-exclamation-triangle"></i> Unable to fetch weather. Please check your connection.
                </div>
            `;
        }
    }
    
    function updateWeatherDisplay(data) {
        let weatherHtml = `
            <div class="weather-main-card mb-4">
                <div class="d-flex justify-content-between align-items-center flex-wrap">
                    <div>
                        <i class="fas fa-map-marker-alt me-1"></i> ${data.location || 'Your Location'}
                        <h2 class="display-4 my-2">${data.current?.temperature || '--'}°C</h2>
                        <div class="fs-5">${data.current?.condition || 'Loading...'}</div>
                        <div class="mt-2">
                            <span class="me-3"><i class="fas fa-tint"></i> ${data.current?.humidity || '--'}% Humidity</span>
                            <span><i class="fas fa-wind"></i> ${data.current?.wind_speed || '--'} km/h</span>
                            <span class="ms-3"><i class="fas fa-sun"></i> Sunrise: ${data.current?.sunrise || '--'}</span>
                            <span class="ms-3"><i class="fas fa-moon"></i> Sunset: ${data.current?.sunset || '--'}</span>
                        </div>
                    </div>
                    <div>
                        <i class="fas fa-cloud-sun fa-5x"></i>
                    </div>
                </div>
            </div>
            <h6 class="mb-3"><i class="fas fa-calendar-week me-2"></i>5-Day Forecast</h6>
            <div class="row">
        `;
        
        if (data.forecast && data.forecast.length > 0) {
            for (let i = 0; i < Math.min(data.forecast.length, 5); i++) {
                const day = data.forecast[i];
                weatherHtml += `
                    <div class="col-md-2 col-6 mb-2">
                        <div class="forecast-card">
                            <div class="fw-bold">${getDayName(day.date)}</div>
                            <div class="small">${day.date}</div>
                            <i class="fas ${getWeatherIcon(day.condition)} fa-2x my-2"></i>
                            <div class="fw-bold">${day.temp_max}°</div>
                            <div class="small text-white-50">${day.temp_min}°</div>
                            <div class="small mt-1"><i class="fas fa-tint"></i> ${day.humidity}%</div>
                            <div class="small"><i class="fas fa-cloud-rain"></i> ${day.rain || 0}mm</div>
                            <div class="small"><i class="fas fa-wind"></i> ${day.wind_speed || 0} km/h</div>
                        </div>
                    </div>
                `;
            }
        }
        weatherHtml += `</div>`;
        
        if (data.alerts && data.alerts.length > 0) {
            weatherHtml += `<div class="alert alert-warning mt-3"><i class="fas fa-exclamation-triangle"></i> ${data.alerts[0].message}</div>`;
        }
        
        document.getElementById('weatherDisplay').innerHTML = weatherHtml;
        
        // Update Nav Widget
        if (data.current) {
            document.getElementById('navWeatherTemp').innerText = `${data.current.temperature}°C`;
            const iconClass = getWeatherIcon(data.current.condition_main || data.current.condition);
            document.getElementById('navWeatherIcon').innerHTML = `<i class="fas ${iconClass} text-warning"></i>`;
        }
    }
    
    function getDayName(dateStr) {
        const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
        const date = new Date(dateStr);
        return days[date.getDay()];
    }
    
    function getWeatherIcon(condition) {
        const icons = {
            'clear': 'fa-sun',
            'clouds': 'fa-cloud',
            'rain': 'fa-cloud-rain',
            'thunderstorm': 'fa-bolt',
            'snow': 'fa-snowflake',
            'mist': 'fa-smog'
        };
        return icons[condition?.toLowerCase()] || 'fa-cloud-sun';
    }
    
    function refreshWeather() {
        if (currentLat && currentLon) {
            showLoading(true);
            getWeatherByCoords(currentLat, currentLon);
            setTimeout(() => showLoading(false), 2000);
        } else {
            detectMyLocation();
        }
    }
    
    // ============================================
    // DETAILED FERTILIZER RECOMMENDATION (Complete)
    // ============================================
    
    const fertilizerDetails = {
        'Wheat': {
            'Loamy': {
                name: 'DAP + Urea',
                qty: '50-60 kg DAP + 40-50 kg Urea per acre',
                method: 'Broadcast and incorporate into soil at 5-7 cm depth',
                schedule: 'Basal at sowing: Apply full DAP + 1/3 Urea. Top dressing: Remaining Urea at 25-30 days after sowing',
                precautions: 'Do not mix DAP and Urea directly. Apply Urea only after irrigation.',
                organicAlt: 'FYM 5-10 tons/acre + Vermicompost 2 tons/acre',
                micronutrients: 'Zinc Sulphate 10-15 kg/acre if deficient'
            },
            'Clay': {
                name: 'Urea + MOP',
                qty: '45-55 kg Urea + 30-40 kg MOP per acre',
                method: 'Broadcast and irrigate immediately',
                schedule: 'Split in 2-3 applications: Basal, after 25 days, after 50 days',
                precautions: 'Avoid waterlogging after application. Use slow-release fertilizers for clay soil.',
                organicAlt: 'FYM 8-12 tons/acre + Green manure',
                micronutrients: 'Zinc + Iron as per soil test'
            },
            'Sandy': {
                name: 'NPK 20:20:20',
                qty: '60-70 kg NPK per acre',
                method: 'Band placement 5 cm away from seed line',
                schedule: 'Split application: 50% basal, 25% at tillering, 25% at flowering',
                precautions: 'Frequent light irrigation needed. Use slow-release fertilizers.',
                organicAlt: 'Compost 3-5 tons/acre + Vermicompost',
                micronutrients: 'Micronutrient mixture 5 kg/acre'
            },
            'Silt': {
                name: 'DAP + Zinc Sulphate',
                qty: '50-60 kg DAP + 10-15 kg Zinc Sulphate per acre',
                method: 'Broadcast and incorporate before sowing',
                schedule: 'Apply DAP as basal. Zinc Sulphate mixed with DAP',
                precautions: 'Apply Zinc Sulphate every 2-3 years only',
                organicAlt: 'FYM 5-8 tons/acre + Biofertilizers',
                micronutrients: 'Zinc is critical for wheat in silt soil'
            }
        },
        'Rice': {
            'Loamy': {
                name: 'Urea + SSP',
                qty: '40-50 kg Urea + 50-60 kg SSP per acre',
                method: 'Broadcast in standing water',
                schedule: 'Basal: SSP + 1/3 Urea. Top dressing: 2/3 Urea split at tillering and panicle initiation',
                precautions: 'Apply Urea in standing water for better absorption',
                organicAlt: 'FYM 10 tons/acre + Green manuring',
                micronutrients: 'Zinc Sulphate 10 kg/acre'
            },
            'Clay': {
                name: 'Urea (split application)',
                qty: '50-60 kg Urea per acre',
                method: 'Broadcast in 2-3 cm standing water',
                schedule: '3 split applications: At transplanting, tillering (25 DAT), panicle initiation (50 DAT)',
                precautions: 'Allow field to dry between applications for clay soil',
                organicAlt: 'FYM + Rice straw compost',
                micronutrients: 'Iron chelate 5 kg/acre'
            },
            'Sandy': {
                name: 'NPK + Zinc',
                qty: '60-70 kg NPK + 10 kg Zinc Sulphate per acre',
                method: 'Broadcast before puddling',
                schedule: 'Apply as basal before transplanting',
                precautions: 'More frequent irrigation needed. Use coated urea.',
                organicAlt: 'Green manure + Vermicompost',
                micronutrients: 'Zinc and Boron recommended'
            },
            'Silt': {
                name: 'DAP + MOP',
                qty: '50 kg DAP + 30 kg MOP per acre',
                method: 'Broadcast at final puddling',
                schedule: 'Basal application at transplanting',
                precautions: 'Maintain proper water level (2-5 cm)',
                organicAlt: 'FYM 8 tons/acre + Blue green algae',
                micronutrients: 'Zinc and Iron mixture'
            }
        },
        'Maize': {
            'Loamy': {
                name: 'NPK 15:15:15 + Urea',
                qty: '50-60 kg NPK + 40-50 kg Urea per acre',
                method: 'Band placement 5 cm from seed and 5 cm deep',
                schedule: 'Basal: Full NPK + 1/3 Urea. Top dressing: 2/3 Urea at knee-high stage',
                precautions: 'Keep fertilizer away from seed to prevent burning',
                organicAlt: 'FYM 8 tons/acre + Poultry manure',
                micronutrients: 'Zinc + Boron foliar spray'
            },
            'Clay': {
                name: 'Urea + DAP',
                qty: '40 kg Urea + 50 kg DAP per acre',
                method: 'Broadcast and incorporate',
                schedule: 'Apply all DAP + 1/2 Urea at sowing. Remaining Urea at knee-high stage',
                precautions: 'Ensure proper drainage. Avoid water stress during tasseling.',
                organicAlt: 'Compost 4 tons/acre + Crop residue',
                micronutrients: 'Ferrous sulphate 10 kg/acre'
            },
            'Sandy': {
                name: 'NPK + Compost',
                qty: '60 kg NPK + 2 tons Compost per acre',
                method: 'Mix compost with soil, apply NPK in bands',
                schedule: 'Split application: 50% basal, 25% at 25 DAS, 25% at 45 DAS',
                precautions: 'Frequent light irrigation essential',
                organicAlt: 'Vermicompost 2 tons + Neem cake',
                micronutrients: 'Complete micronutrient mixture'
            },
            'Silt': {
                name: 'DAP + Potash',
                qty: '50 kg DAP + 30 kg MOP per acre',
                method: 'Band placement near root zone',
                schedule: 'Apply as basal at sowing time',
                precautions: 'Maintain consistent moisture for nutrient availability',
                organicAlt: 'FYM + Biofertilizers (Azotobacter)',
                micronutrients: 'Zinc Sulphate 10 kg/acre'
            }
        }
    };
    
    function getDetailedFertilizerRecommendation() {
        const crop = document.getElementById('fertCrop').value;
        const soil = document.getElementById('fertSoil').value;
        const resultDiv = document.getElementById('fertilizerResult');
        
        resultDiv.innerHTML = '<div class="spinner-border text-success"></div><p>Loading recommendations...</p>';
        
        // Get from local database or use fallback
        let details = fertilizerDetails[crop]?.[soil];
        
        if (!details) {
            details = {
                name: 'Balanced NPK fertilizer',
                qty: '50-60 kg NPK 15:15:15 per acre',
                method: 'Broadcast evenly and incorporate into soil',
                schedule: 'Apply as basal at sowing and top dressing at 30-40 days after sowing',
                precautions: 'Conduct soil test for accurate recommendation',
                organicAlt: 'FYM 5-10 tons per acre',
                micronutrients: 'Apply based on soil test results'
            };
        }
        
        resultDiv.innerHTML = `
            <div class="info-card">
                <div class="row">
                    <div class="col-md-12">
                        <h6><i class="fas fa-flask me-2"></i>${details.name}</h6>
                        <hr>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-weight-hanging me-1"></i> 📦 Quantity:</strong><br>
                            ${details.qty}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-hand-peace me-1"></i> 🧪 Application Method:</strong><br>
                            ${details.method}
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-calendar-alt me-1"></i> 📅 Schedule:</strong><br>
                            ${details.schedule}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-shield-alt me-1"></i> ⚠️ Precautions:</strong><br>
                            ${details.precautions}
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-leaf me-1"></i> 🌱 Organic Alternative:</strong><br>
                            ${details.organicAlt}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-microscope me-1"></i> 🧪 Micronutrients:</strong><br>
                            ${details.micronutrients}
                        </div>
                    </div>
                </div>
                <div class="mt-2 text-muted small">
                    <i class="fas fa-info-circle me-1"></i> 💡 Tip: Apply fertilizer in the morning or evening. Water immediately after application for best results.
                </div>
            </div>
        `;
    }
    
    // ============================================
    // DETAILED IRRIGATION ADVICE (Complete)
    // ============================================
    
    const irrigationDetails = {
        'Loamy': {
            method: 'Drip or Sprinkler Irrigation',
            frequency: 'Every 5-7 days',
            duration: '2-3 hours per session',
            bestTime: 'Early morning (5 AM - 8 AM)',
            waterRequirement: '25-30 mm per irrigation',
            advantage: 'Ideal for most crops. Good water holding capacity.'
        },
        'Clay': {
            method: 'Flood or Furrow Irrigation',
            frequency: 'Every 7-10 days',
            duration: '4-6 hours per session',
            bestTime: 'Early morning',
            waterRequirement: '50-60 mm per irrigation',
            advantage: 'Retains water well. Less frequent irrigation needed.'
        },
        'Sandy': {
            method: 'Drip Irrigation (Recommended)',
            frequency: 'Every 2-3 days',
            duration: '30-45 minutes per session',
            bestTime: 'Early morning or evening',
            waterRequirement: '15-20 mm per irrigation',
            advantage: 'Light but frequent irrigation prevents nutrient leaching.'
        },
        'Silt': {
            method: 'Sprinkler or Furrow Irrigation',
            frequency: 'Every 4-5 days',
            duration: '2-3 hours per session',
            bestTime: 'Morning hours',
            waterRequirement: '30-35 mm per irrigation',
            advantage: 'Good water holding capacity. Responds well to sprinkler.'
        }
    };
    
    const cropIrrigationTips = {
        'Wheat': 'Critical irrigation stages: Crown root initiation (20-25 DAS), Flowering (60-65 DAS), Grain filling (90-95 DAS). Avoid water stress during flowering.',
        'Rice': 'Maintain 2-5 cm standing water for 2-3 weeks after transplanting. Allow field to dry 10-15 days before harvest.',
        'Maize': 'Most sensitive to drought during tasseling (50-55 DAS) and silking (60-65 DAS). Ensure adequate moisture at these stages.',
        'Cotton': 'Avoid irrigation during peak flowering. Critical at square formation (40-45 DAS) and boll development (80-90 DAS).',
        'Potato': 'Requires regular moisture throughout growing period. Avoid waterlogging to prevent tuber rot. Stop irrigation 2 weeks before harvest.',
        'Sugarcane': 'Requires consistent moisture. Irrigate every 10-15 days during grand growth phase (90-270 DAS).',
        'Tomato': 'Avoid fluctuations in soil moisture to prevent blossom end rot and fruit cracking. Water deeply but infrequently.'
    };
    
    function getDetailedIrrigationAdvice() {
        const crop = document.getElementById('irrCrop').value;
        const soil = document.getElementById('irrSoil').value;
        const resultDiv = document.getElementById('irrigationResult');
        
        const advice = irrigationDetails[soil] || irrigationDetails['Loamy'];
        const cropTip = cropIrrigationTips[crop] || 'Monitor soil moisture regularly. Avoid water stress during critical growth stages like flowering and fruit development.';
        
        resultDiv.innerHTML = `
            <div class="info-card">
                <div class="row">
                    <div class="col-md-12">
                        <h6><i class="fas fa-tint me-2"></i>Irrigation Schedule for ${crop} (${soil} Soil)</h6>
                        <hr>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-water me-1"></i> 🚿 Method:</strong><br>
                            ${advice.method}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-clock me-1"></i> ⏰ Frequency:</strong><br>
                            ${advice.frequency}
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-hourglass-half me-1"></i> ⏱️ Duration:</strong><br>
                            ${advice.duration}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-sun me-1"></i> 🌅 Best Time:</strong><br>
                            ${advice.bestTime}
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-droplet me-1"></i> 💧 Water Requirement:</strong><br>
                            ${advice.waterRequirement}
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="detail-card">
                            <strong><i class="fas fa-check-circle me-1"></i> ✅ Advantage:</strong><br>
                            ${advice.advantage}
                        </div>
                    </div>
                </div>
                <div class="mt-2">
                    <div class="detail-card" style="background: #e3f2fd;">
                        <strong><i class="fas fa-lightbulb me-1"></i> 🌾 Crop-Specific Tip:</strong><br>
                        ${cropTip}
                    </div>
                </div>
                <div class="mt-2 text-muted small">
                    <i class="fas fa-info-circle me-1"></i> 💡 Tip: Water in early morning to reduce evaporation. Check soil moisture before irrigating.
                </div>
            </div>
        `;
    }
    
    // ============================================
    // PEST & DISEASE DETECTION
    // ============================================
    
    async function detectPest() {
        const fileInput = document.getElementById('pestImage');
        if (!fileInput.files.length) { alert('Please select an image first'); return; }
        
        const resultDiv = document.getElementById('pestResult');
        resultDiv.innerHTML = '<div class="spinner-border text-success"></div><p>Analyzing...</p>';
        
        const formData = new FormData();
        formData.append('image', fileInput.files[0]);
        
        try {
            const response = await fetch('/detect_pest', { method: 'POST', body: formData });
            const data = await response.json();
            
            if (data.success) {
                resultDiv.innerHTML = `<div class="info-card">
                    <strong>🐛 Detected Pest: ${data.pest}</strong><br>
                    <strong>Confidence:</strong> ${data.confidence}%<br><br>
                    <strong>Treatment Recommendation:</strong><br>
                    ${data.treatment}
                </div>`;
            } else {
                resultDiv.innerHTML = `<div class="alert alert-warning">${data.error || 'Could not detect pest'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
        }
    }
    
    async function detectDisease() {
        const fileInput = document.getElementById('diseaseImage');
        if (!fileInput.files.length) { alert('Please select an image first'); return; }
        
        const resultDiv = document.getElementById('diseaseResult');
        resultDiv.innerHTML = '<div class="spinner-border text-success"></div><p>Analyzing...</p>';
        
        const formData = new FormData();
        formData.append('image', fileInput.files[0]);
        
        try {
            const response = await fetch('/detect_disease', { method: 'POST', body: formData });
            const data = await response.json();
            
            if (data.success) {
                resultDiv.innerHTML = `<div class="info-card">
                    <strong>🦠 Detected Disease: ${data.disease}</strong><br>
                    <strong>Confidence:</strong> ${data.confidence}%<br><br>
                    <strong>Treatment Recommendation:</strong><br>
                    ${data.treatment}
                </div>`;
            } else {
                resultDiv.innerHTML = `<div class="alert alert-warning">${data.error || 'Could not detect disease'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
        }
    }
    
    // ============================================
    // CROP GROWTH TRACKER
    // ============================================
    
    async function loadUserSessions() {
        try {
            const response = await fetch('/api/user/sessions');
            const data = await response.json();
            if (data.active_sessions && data.active_sessions.length > 0 && !currentSessionId) {
                currentSessionId = data.active_sessions[0].id;
                await loadGrowthStatus();
            }
        } catch (error) { console.error('Error:', error); }
    }
    
    async function loadGrowthStatus() {
        if (!currentSessionId) return;
        
        try {
            const response = await fetch(`/crop/status/${currentSessionId}`);
            const data = await response.json();
            
            if (data.success) {
                document.getElementById('noSessionView').style.display = 'none';
                document.getElementById('activeSessionView').style.display = 'block';
                
                document.getElementById('growthStatus').innerHTML = `
                    <div class="alert alert-success">
                        <strong>🌾 ${data.crop}</strong> - Day ${data.current_day} of ${data.total_days}<br>
                        📍 Current Stage: <strong>${data.current_stage}</strong><br>
                        📊 Progress: ${data.progress_percent}%
                        <div class="progress-container mt-2">
                            <div class="progress-fill" style="width: ${data.progress_percent}%"></div>
                        </div>
                    </div>
                `;
                
                let tasksHtml = '';
                for (const task of data.today_tasks) {
                    tasksHtml += `
                        <div class="task-item">
                            <input type="checkbox" class="task-checkbox" data-task="${task.task}">
                            <div class="flex-grow-1">${task.task}</div>
                            <span class="priority-badge priority-${task.priority}">${task.priority}</span>
                        </div>
                    `;
                }
                document.getElementById('dailyTasks').innerHTML = tasksHtml || '<div class="text-muted">No tasks for today</div>';
                
                document.getElementById('quickStats').innerHTML = `
                    <div class="info-card">
                        <div><i class="fas fa-seedling"></i> Stage: ${data.current_stage}</div>
                        <div><i class="fas fa-chart-line"></i> Progress: ${data.progress_percent}%</div>
                        <div><i class="fas fa-calendar-day"></i> ${data.current_day}/${data.total_days} days</div>
                    </div>
                `;
            }
        } catch (error) { console.error('Error:', error); }
    }
    
    document.getElementById('advisoryForm').onsubmit = async (e) => {
        e.preventDefault();
        const formData = new FormData(e.target);
        const data = Object.fromEntries(formData.entries());
        
        showLoading(true);
        try {
            const response = await fetch('/crop/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    crop_type: data.Crop_Type,
                    soil_type: data.Soil_Type,
                    sowing_date: data.sowing_date || new Date().toISOString().split('T')[0]
                })
            });
            const result = await response.json();
            if (result.success) {
                currentSessionId = result.session_id;
                await loadGrowthStatus();
                showMessage('Crop session started successfully!', 'success');
            } else { showMessage('Error: ' + result.error, 'error'); }
        } catch (error) { showMessage('Error: ' + error.message, 'error'); }
        finally { showLoading(false); }
    };
    
    document.getElementById('completeDayBtn').onclick = async () => {
        if (!currentSessionId) return;
        const checkboxes = document.querySelectorAll('.task-checkbox:checked');
        const completedTasks = Array.from(checkboxes).map(cb => cb.getAttribute('data-task'));
        const notes = document.getElementById('dailyNotes')?.value || '';
        
        showLoading(true);
        try {
            const statusRes = await fetch(`/crop/status/${currentSessionId}`);
            const statusData = await statusRes.json();
            const response = await fetch('/crop/daily_update', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    session_id: currentSessionId,
                    day_number: statusData.current_day,
                    tasks_completed: completedTasks,
                    notes: notes,
                    overall_health: 'Good'
                })
            });
            const data = await response.json();
            if (data.success) {
                showMessage(data.message, 'success');
                await loadGrowthStatus();
                document.getElementById('dailyNotes').value = '';
            } else { showMessage('Error: ' + data.error, 'error'); }
        } catch (error) { showMessage('Error: ' + error.message, 'error'); }
        finally { showLoading(false); }
    };
    
    document.getElementById('harvestBtn').onclick = async () => {
        if (!confirm('Harvest this crop?')) return;
        showLoading(true);
        try {
            const response = await fetch(`/crop/harvest/${currentSessionId}`, { method: 'POST' });
            const data = await response.json();
            if (data.success) {
                showMessage(data.message, 'success');
                document.getElementById('noSessionView').style.display = 'block';
                document.getElementById('activeSessionView').style.display = 'none';
                currentSessionId = null;
            } else { showMessage('Error: ' + data.error, 'error'); }
        } catch (error) { showMessage('Error: ' + error.message, 'error'); }
        finally { showLoading(false); }
    };
    
    function showMessage(message, type) {
        const msgDiv = document.getElementById('statusMessage');
        msgDiv.innerHTML = `<div class="alert alert-${type === 'success' ? 'success' : 'danger'} alert-dismissible fade show">${message}<button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`;
        setTimeout(() => { if (msgDiv.innerHTML) msgDiv.innerHTML = ''; }, 5000);
    }
    
    function showLoading(show) {
        const overlay = document.getElementById('loadingOverlay');
        if (show) overlay.classList.add('show');
        else overlay.classList.remove('show');
    }
    
    document.getElementById('sowingDate').value = new Date().toISOString().split('T')[0];
    
    // Auto-load recommendations on page load
    setTimeout(() => {
        getDetailedFertilizerRecommendation();
        getDetailedIrrigationAdvice();
    }, 1000);
</script>
</body>
</html>
'''

# ============================================
# ROUTES
# ============================================

@app.route('/')
def home():
    if not current_user.is_authenticated:
        return redirect(url_for('login'))
    return render_template_string(HTML_FORM)

@app.route('/weather/forecast', methods=['POST'])
def get_weather_forecast():
    try:
        data = request.json
        
        # Check if lat/lon provided directly
        if 'lat' in data and 'lon' in data:
            lat, lon = data['lat'], data['lon']
            location_name = data.get('name', 'Your Location')
            country = data.get('country', '')
        else:
            # Use city name as before
            location = data.get('location')
            if not location:
                return jsonify({'error': 'Location required'}), 400
            coords = weather_service.get_coordinates(location)
            if not coords:
                return jsonify({'error': f'Location "{location}" not found'}), 404
            lat, lon = coords['latitude'], coords['longitude']
            location_name = coords['name']
            country = coords.get('country', '')
        
        # Get current weather
        current = weather_service.get_current_weather(lat, lon)
        
        # If location_name is generic, try to use the name from current weather
        if current and current.get('name') and location_name == 'Your Location':
            location_name = current['name']
        
        # Get forecast using coordinates
        forecast_data = weather_service.get_weather_forecast(lat, lon, data.get('days', 5))
        
        return jsonify({
            'success': True,
            'location': location_name,
            'country': country,
            'lat': lat,
            'lon': lon,
            'current': current,
            'forecast': forecast_data['forecast'] if forecast_data else [],
            'alerts': forecast_data['alerts'] if forecast_data else []
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def safe_float(value, default=6.5):
    """Safely convert any value to float"""
    try:
        if value is None or value == '':
            return default
        return float(value)
    except (ValueError, TypeError):
        return default

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Get crop and soil type (required)
        crop = data.get('Crop_Type', 'Wheat')
        soil = data.get('Soil_Type', 'Loamy')
        
        # Optional user inputs (if provided, use them)
        nitrogen = safe_float(data.get('Nitrogen_Level'), default=50.0)
        phosphorus = safe_float(data.get('Phosphorus_Level'), default=40.0)
        potassium = safe_float(data.get('Potassium_Level'), default=60.0)
        soil_ph = safe_float(data.get('Soil_pH'), default=6.5)
        
        # ============================================
        # FERTILIZER RECOMMENDATION (Rule-based based on Crop & Soil)
        # ============================================
        
        # Since the interface now only accepts Crop and Soil type, the ML model
        # which heavily relies on NPK inputs will always output the same result.
        # We bypass it and directly use the dynamic rule-based tables.
        fertilizer = get_fertilizer_by_crop_soil(crop, soil)
        
        # ============================================
        # GENERATE COMPLETE RECOMMENDATIONS
        # ============================================
        
        recommendations = generate_complete_recommendations(crop, soil, fertilizer, nitrogen, phosphorus, potassium, soil_ph)
        
        return jsonify({
            'success': True,
            'fertilizer': fertilizer,
            'recommendations': recommendations
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def get_fertilizer_by_crop_soil(crop, soil):
    """Fallback rule-based fertilizer recommendation"""
    lookup = {
        ('Wheat', 'Loamy'): 'DAP + Urea',
        ('Wheat', 'Clay'): 'Urea + MOP',
        ('Wheat', 'Sandy'): 'NPK 20:20:20',
        ('Rice', 'Loamy'): 'Urea + SSP',
        ('Rice', 'Clay'): 'Urea (split application)',
        ('Maize', 'Loamy'): 'NPK 15:15:15',
        ('Cotton', 'Loamy'): 'DAP + Urea + Zinc',
        ('Potato', 'Loamy'): 'NPK + Potash',
        ('Sugarcane', 'Loamy'): 'Urea + DAP + Potash',
        ('Tomato', 'Loamy'): 'NPK + Calcium',
    }
    return lookup.get((crop, soil), 'Balanced NPK fertilizer')


def generate_complete_recommendations(crop, soil, fertilizer, n, p, k, ph):
    """Generate comprehensive recommendations"""
    
    # ============================================
    # 1. FERTILIZER SCHEDULE
    # ============================================
    
    schedule = get_fertilizer_schedule(crop, fertilizer)
    
    # ============================================
    # 2. APPLICATION METHOD
    # ============================================
    
    application_method = get_application_method(fertilizer, soil)
    
    # ============================================
    # 3. QUANTITY (kg per acre)
    # ============================================
    
    quantity = get_fertilizer_quantity(crop, soil, fertilizer)
    
    # ============================================
    # 4. SOIL AMENDMENTS (based on pH)
    # ============================================
    
    soil_amendments = get_soil_amendments(ph)
    
    # ============================================
    # 5. NUTRIENT DEFICIENCY DETECTION
    # ============================================
    
    deficiencies = detect_deficiencies(n, p, k, crop)
    
    # ============================================
    # 6. ORGANIC ALTERNATIVES
    # ============================================
    
    organic_alternatives = get_organic_alternatives(crop)
    
    # ============================================
    # 7. PRECAUTIONS
    # ============================================
    
    precautions = get_precautions(fertilizer)
    
    # ============================================
    # 8. IRRIGATION RECOMMENDATION
    # ============================================
    
    irrigation = get_irrigation_recommendation(soil, crop)
    
    # ============================================
    # 9. BEST TIME TO APPLY
    # ============================================
    
    best_time = get_best_application_time(crop)
    
    return {
        'fertilizer_name': fertilizer,
        'schedule': schedule,
        'application_method': application_method,
        'quantity_per_acre': quantity,
        'soil_amendments': soil_amendments,
        'deficiencies_detected': deficiencies,
        'organic_alternatives': organic_alternatives,
        'precautions': precautions,
        'irrigation_recommendation': irrigation,
        'best_application_time': best_time,
        'summary': f"Apply {fertilizer} at {quantity}. {schedule['frequency']}. {precautions}"
    }


def get_fertilizer_schedule(crop, fertilizer):
    """Get application schedule based on crop"""
    
    schedules = {
        'Wheat': {
            'basal': 'At sowing time',
            'top_dressing': '25-30 days after sowing',
            'second_dressing': '60-65 days after sowing (for irrigated)',
            'frequency': '2-3 split applications'
        },
        'Rice': {
            'basal': 'At transplanting',
            'top_dressing': '20-25 days after transplanting',
            'second_dressing': '45-50 days after transplanting (panicle initiation)',
            'frequency': '3 split applications for hybrid varieties'
        },
        'Maize': {
            'basal': 'At sowing',
            'top_dressing': '25-30 days after sowing',
            'second_dressing': '45-50 days after sowing (tasseling stage)',
            'frequency': '2-3 applications'
        },
        'Cotton': {
            'basal': 'At sowing',
            'top_dressing': 'At square formation (40-45 DAS)',
            'second_dressing': 'At boll formation (70-80 DAS)',
            'frequency': '2-3 split applications'
        },
        'Potato': {
            'basal': 'At planting time',
            'top_dressing': '25-30 days after planting (earthing up)',
            'frequency': '2 applications'
        },
        'Sugarcane': {
            'basal': 'At planting',
            'top_dressing': 'At tillering (45-60 days)',
            'second_dressing': 'At grand growth (90-120 days)',
            'frequency': '3-4 split applications'
        },
        'Tomato': {
            'basal': 'At transplanting',
            'top_dressing': '20-25 days after transplanting',
            'second_dressing': 'At flowering/fruiting stage',
            'frequency': '3-4 applications for long duration varieties'
        }
    }
    
    return schedules.get(crop, {
        'basal': 'At sowing/planting time',
        'top_dressing': '30-40 days after planting',
        'frequency': '2 split applications recommended'
    })


def get_application_method(fertilizer, soil):
    """Get application method based on fertilizer type and soil"""
    
    if 'DAP' in fertilizer:
        return {
            'method': 'Broadcast and incorporate into soil',
            'depth': '5-7 cm deep',
            'tip': 'Do not mix with Urea directly'
        }
    elif 'Urea' in fertilizer:
        return {
            'method': 'Broadcast or band placement',
            'depth': '2-3 cm below soil surface',
            'tip': 'Irrigate immediately after application to prevent nitrogen loss'
        }
    elif 'NPK' in fertilizer:
        return {
            'method': 'Broadcast evenly or band placement',
            'depth': '5-8 cm deep near root zone',
            'tip': 'Apply before irrigation for better solubility'
        }
    elif 'MOP' in fertilizer:
        return {
            'method': 'Broadcast and incorporate',
            'depth': '5-10 cm deep',
            'tip': 'Avoid application just before heavy rain'
        }
    elif 'Zinc' in fertilizer:
        return {
            'method': 'Soil application or foliar spray',
            'depth': 'Soil: 5-7 cm deep / Foliar: 0.5% solution',
            'tip': 'For foliar spray, use in evening hours'
        }
    else:
        return {
            'method': 'Broadcast evenly',
            'depth': '5-8 cm incorporation',
            'tip': 'Apply based on soil test recommendations'
        }


def get_fertilizer_quantity(crop, soil, fertilizer):
    """Get recommended quantity per acre"""
    
    quantities = {
        ('Wheat', 'Loamy'): '50-60 kg DAP + 40-50 kg Urea per acre',
        ('Wheat', 'Clay'): '45-55 kg Urea + 30-40 kg MOP per acre',
        ('Wheat', 'Sandy'): '60-70 kg NPK 20:20:20 per acre',
        ('Rice', 'Loamy'): '40-50 kg Urea (basal) + 30-40 kg Urea (top dressing) per acre',
        ('Rice', 'Clay'): '50-60 kg Urea split in 3 applications',
        ('Maize', 'Loamy'): '50-60 kg NPK 15:15:15 + 40-50 kg Urea per acre',
        ('Cotton', 'Loamy'): '60-70 kg DAP + 40-50 kg Urea per acre',
        ('Potato', 'Loamy'): '80-100 kg NPK + 40-50 kg Potash per acre',
        ('Sugarcane', 'Loamy'): '100-120 kg Urea + 60-70 kg DAP + 50-60 kg MOP per acre',
        ('Tomato', 'Loamy'): '60-70 kg NPK + 30-40 kg Calcium nitrate per acre'
    }
    
    return quantities.get((crop, soil), 'As per soil test recommendation (typically 50-60 kg per acre)')


def get_soil_amendments(ph):
    """Recommend soil amendments based on pH"""
    
    if ph < 5.5:
        return {
            'condition': 'Acidic Soil',
            'amendment': 'Apply lime (dolomite)',
            'quantity': '500-1000 kg per acre',
            'timing': '2-3 months before planting',
            'benefit': 'Raises pH, adds calcium and magnesium'
        }
    elif ph > 7.5:
        return {
            'condition': 'Alkaline Soil',
            'amendment': 'Apply gypsum or sulfur',
            'quantity': '200-400 kg gypsum per acre',
            'timing': '4-6 weeks before planting',
            'benefit': 'Lowers pH, improves nutrient availability'
        }
    else:
        return {
            'condition': 'Optimal pH Range',
            'amendment': 'No amendment needed',
            'quantity': 'None',
            'timing': 'N/A',
            'benefit': 'pH is ideal for nutrient uptake'
        }


def detect_deficiencies(n, p, k, crop):
    """Detect nutrient deficiencies based on levels"""
    
    deficiencies = []
    
    # Nitrogen deficiency
    if n < 40:
        deficiencies.append({
            'nutrient': 'Nitrogen',
            'level': f'{n} mg/kg (Low)',
            'symptoms': 'Yellowing of older leaves, stunted growth',
            'remedy': 'Apply Urea (30-40 kg/acre) or DAP (50-60 kg/acre)'
        })
    elif n > 120:
        deficiencies.append({
            'nutrient': 'Nitrogen',
            'level': f'{n} mg/kg (High)',
            'symptoms': 'Excessive vegetative growth, delayed maturity',
            'remedy': 'Reduce nitrogen application, increase potash'
        })
    
    # Phosphorus deficiency
    if p < 30:
        deficiencies.append({
            'nutrient': 'Phosphorus',
            'level': f'{p} mg/kg (Low)',
            'symptoms': 'Purplish leaves, poor root development',
            'remedy': 'Apply DAP or SSP (50-60 kg/acre)'
        })
    
    # Potassium deficiency
    if k < 50:
        deficiencies.append({
            'nutrient': 'Potassium',
            'level': f'{k} mg/kg (Low)',
            'symptoms': 'Yellowing at leaf edges, scorching',
            'remedy': 'Apply MOP (40-50 kg/acre)'
        })
    
    if not deficiencies:
        deficiencies.append({
            'nutrient': 'All major nutrients',
            'level': 'Optimal range',
            'symptoms': 'No visible deficiency symptoms',
            'remedy': 'Maintain current fertilizer schedule'
        })
    
    return deficiencies


def get_organic_alternatives(crop):
    """Provide organic alternatives"""
    
    return {
        'farm_yard_manure': '5-10 tons per acre, apply 15-20 days before sowing',
        'compost': '3-5 tons per acre',
        'vermicompost': '1-2 tons per acre',
        'green_manure': 'Grow sunhemp or dhaincha, incorporate at 50-60 days',
        'biofertilizers': {
            'nitrogen_fixers': 'Azotobacter/Azospirillum (2 kg/acre seed treatment)',
            'phosphate_solubilizers': 'PSB culture (2 kg/acre)',
            'potash_mobilizers': 'KMB (1-2 kg/acre)'
        },
        'note': 'Combine organic manures with biofertilizers for best results'
    }


def get_precautions(fertilizer):
    """Safety precautions for fertilizer application"""
    
    return [
        'Apply fertilizer in the morning or evening, avoid midday heat',
        'Ensure soil has adequate moisture before application',
        'Wear protective gloves and mask during handling',
        'Store fertilizers in cool, dry place away from children',
        'Do not over-apply - follow recommended quantities',
        'Irrigate immediately after urea application to prevent volatilization',
        'Maintain proper spacing for even distribution',
        'Keep records of application dates and quantities'
    ]


def get_irrigation_recommendation(soil, crop):
    """Irrigation recommendations based on soil and crop"""
    
    base_guide = {
        'Sandy': {
            'frequency': 'Every 2-3 days',
            'method': 'Drip irrigation ideal',
            'duration': 'Short, frequent irrigation (30-45 minutes)',
            'tip': 'Light but frequent irrigation prevents nutrient leaching'
        },
        'Clay': {
            'frequency': 'Every 7-10 days',
            'method': 'Flood or furrow irrigation',
            'duration': 'Longer duration (4-6 hours)',
            'tip': 'Avoid waterlogging, ensure proper drainage'
        },
        'Silt': {
            'frequency': 'Every 4-5 days',
            'method': 'Sprinkler or furrow',
            'duration': 'Medium duration (2-3 hours)',
            'tip': 'Maintain consistent moisture'
        },
        'Loamy': {
            'frequency': 'Every 5-7 days',
            'method': 'Drip or sprinkler',
            'duration': '2-3 hours',
            'tip': 'Ideal soil for most irrigation methods'
        }
    }
    
    crop_needs = {
        'Wheat': 'Critical stages: Crown root initiation, flowering, grain filling',
        'Rice': 'Keep standing water for 2-3 weeks after transplanting',
        'Maize': 'Critical: Tasseling and silking stage',
        'Cotton': 'Avoid irrigation during flowering, critical at boll formation',
        'Potato': 'Regular moisture, avoid waterlogging',
        'Sugarcane': 'Irrigate every 10-15 days during grand growth',
        'Tomato': 'Consistent moisture, avoid fluctuations'
    }
    
    result = base_guide.get(soil, base_guide['Loamy'])
    result['crop_specific'] = crop_needs.get(crop, 'Irrigate based on soil moisture monitoring')
    
    return result


def get_best_application_time(crop):
    """Best time to apply fertilizer"""
    
    times = {
        'Wheat': 'At sowing: October-November. Top dressing: December-January',
        'Rice': 'Basal at transplanting (June-July). Top dressing at tillering (August)',
        'Maize': 'Basal at onset of monsoon. Top dressing at knee-high stage',
        'Cotton': 'Basal pre-sowing. Top dressing at square formation (August-September)',
        'Potato': 'October-November planting. Apply at earthing up (December)',
        'Sugarcane': 'At planting (February-March). Second dose at tillering (May-June)',
        'Tomato': 'Throughout growing season with 3-4 split applications'
    }
    
    return times.get(crop, 'Apply as per crop growth stage recommendations')
    
# ============================================
# DISEASE DETECTION ROUTE - ADD THIS HERE
# ============================================

@app.route('/detect_disease', methods=['POST'])
def detect_disease():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        image = request.files['image']
        temp_path = 'temp_leaf.jpg'
        image.save(temp_path)
        
        # Make prediction using the predictor
        result = predictor.predict(temp_path)
        
        # Clean up
        os.remove(temp_path)
        
        return jsonify({
            'success': True,
            'disease': result['disease'],
            'confidence': result['confidence'],
            'treatment': result['treatment'],
            'is_healthy': result['is_healthy']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500



# ============================================
# WEATHER ROUTES
# ============================================

@app.route('/weather/current', methods=['POST'])
def get_current_weather():
    """Get current weather for a location"""
    try:
        data = request.json
        location = data.get('location')
        
        if not location:
            return jsonify({'error': 'Location required'}), 400
        
        result = weather_service.get_weather_by_city(location, 1)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 404
        
        return jsonify({
            'success': True,
            'location': result['location']['name'],
            'current': result['current']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500



@app.route('/weather/irrigation_advice', methods=['POST'])
def get_irrigation_advice():
    """Get irrigation advice based on weather forecast"""
    try:
        data = request.json
        location = data.get('location')
        crop = data.get('crop', 'Wheat')
        
        if not location:
            return jsonify({'error': 'Location required'}), 400
        
        result = weather_service.get_weather_by_city(location, 3)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 404
        
        advice = weather_service.get_irrigation_advice(result['forecast'], crop)
        
        return jsonify({
            'success': True,
            'location': result['location']['name'],
            'crop': crop,
            'advice': advice,
            'alerts': result['alerts']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/weather/air_quality', methods=['POST'])
def get_air_quality():
    """Get air quality data for a location"""
    try:
        data = request.json
        location = data.get('location')
        
        if not location:
            return jsonify({'error': 'Location required'}), 400
        
        # Get coordinates
        coords = weather_service.get_coordinates(location)
        if not coords:
            return jsonify({'error': f'Location "{location}" not found'}), 404
        
        # Get air quality
        aqi = weather_service.get_air_quality(coords['latitude'], coords['longitude'])
        
        return jsonify({
            'success': True,
            'location': coords['name'],
            'air_quality': aqi
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================
# AUTHENTICATION ROUTES
# ============================================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    error = None
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        
        username = data.get('username')
        password = data.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            if request.is_json:
                return jsonify({'success': True, 'redirect': url_for('home')})
            return redirect(url_for('home'))
        else:
            error = 'Invalid username or password'
    
    if request.is_json:
        return jsonify({'success': False, 'error': error})
    return render_login_page(error)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    error = None
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        full_name = data.get('full_name', '')
        phone = data.get('phone', '')
        village = data.get('village', '')
        district = data.get('district', '')
        state = data.get('state', '')
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            error = 'Username already exists'
        elif User.query.filter_by(email=email).first():
            error = 'Email already registered'
        else:
            user = User(
                username=username,
                email=email,
                full_name=full_name,
                phone=phone,
                village=village,
                district=district,
                state=state
            )
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            
            login_user(user)
            if request.is_json:
                return jsonify({'success': True, 'redirect': url_for('home')})
            return redirect(url_for('home'))
    
    if request.is_json:
        return jsonify({'success': False, 'error': error})
    return render_register_page(error)


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    return render_dashboard_page()


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        
        current_user.full_name = data.get('full_name', current_user.full_name)
        current_user.phone = data.get('phone', current_user.phone)
        current_user.village = data.get('village', current_user.village)
        current_user.district = data.get('district', current_user.district)
        current_user.state = data.get('state', current_user.state)
        
        if data.get('new_password'):
            current_user.set_password(data.get('new_password'))
        
        db.session.commit()
        
        if request.is_json:
            return jsonify({'success': True, 'message': 'Profile updated'})
    
    return render_profile_page()


@app.route('/api/user/sessions')
@login_required
def get_user_sessions():
    sessions = CropSession.query.filter_by(user_id=current_user.id, is_active=True).all()
    completed_sessions = CropSession.query.filter_by(user_id=current_user.id, is_active=False).all()
    
    return jsonify({
        'active_sessions': [{
            'id': s.id,
            'crop': s.crop_type,
            'sowing_date': s.sowing_date.strftime('%Y-%m-%d'),
            'current_day': s.current_day,
            'current_stage': s.current_stage,
            'progress': s.get_stage_progress()
        } for s in sessions],
        'completed_sessions': [{
            'id': s.id,
            'crop': s.crop_type,
            'sowing_date': s.sowing_date.strftime('%Y-%m-%d'),
            'harvest_date': (s.sowing_date + timedelta(days=s.get_crop_duration())).strftime('%Y-%m-%d')
        } for s in completed_sessions]
    })

    # ============================================
# CROP GROWTH STAGE HELPERS
# ============================================

def get_daily_tasks(crop_type, growth_stage, day_number):
    """Get recommended tasks for the current growth stage"""
    
    tasks = {
        'Germination': [
            {'task': 'Check soil moisture daily', 'priority': 'high'},
            {'task': 'Ensure proper temperature for germination', 'priority': 'high'},
            {'task': 'Protect seeds from birds', 'priority': 'medium'},
            {'task': 'Apply starter fertilizer if not done', 'priority': 'medium'}
        ],
        'Seedling': [
            {'task': 'Thin seedlings to proper spacing', 'priority': 'high'},
            {'task': 'Apply light irrigation', 'priority': 'high'},
            {'task': 'Watch for damping off disease', 'priority': 'medium'},
            {'task': 'Apply nitrogen fertilizer', 'priority': 'medium'}
        ],
        'Vegetative': [
            {'task': 'Apply recommended fertilizer', 'priority': 'high'},
            {'task': 'Monitor for pest infestation', 'priority': 'high'},
            {'task': 'Irrigate as per schedule', 'priority': 'high'},
            {'task': 'Weed control', 'priority': 'medium'}
        ],
        'Tillering': [
            {'task': 'Apply nitrogen top dressing', 'priority': 'high'},
            {'task': 'Maintain adequate moisture', 'priority': 'high'},
            {'task': 'Monitor for stem borers', 'priority': 'high'},
            {'task': 'Ensure proper spacing', 'priority': 'medium'}
        ],
        'Flowering': [
            {'task': 'Avoid water stress', 'priority': 'critical'},
            {'task': 'Apply potash for flower development', 'priority': 'high'},
            {'task': 'Monitor for flower/fruit pests', 'priority': 'high'},
            {'task': 'Avoid pesticide application during peak flowering', 'priority': 'medium'}
        ],
        'Fruit Set': [
            {'task': 'Maintain consistent moisture', 'priority': 'critical'},
            {'task': 'Apply calcium to prevent blossom end rot', 'priority': 'high'},
            {'task': 'Support heavy branches', 'priority': 'medium'},
            {'task': 'Monitor fruit for pests', 'priority': 'high'}
        ],
        'Grain Filling': [
            {'task': 'Ensure adequate irrigation', 'priority': 'critical'},
            {'task': 'Protect from birds', 'priority': 'high'},
            {'task': 'Apply last dose of fertilizer', 'priority': 'medium'},
            {'task': 'Monitor for grain pests', 'priority': 'high'}
        ],
        'Ripening': [
            {'task': 'Reduce irrigation', 'priority': 'high'},
            {'task': 'Prepare for harvest', 'priority': 'high'},
            {'task': 'Monitor for harvest readiness', 'priority': 'high'},
            {'task': 'Plan for storage', 'priority': 'medium'}
        ]
    }
    
    # Get tasks for current stage, or default tasks
    stage_tasks = tasks.get(growth_stage, [
        {'task': f'Continue regular care for {crop_type}', 'priority': 'medium'},
        {'task': 'Monitor crop health daily', 'priority': 'high'},
        {'task': 'Maintain irrigation schedule', 'priority': 'high'}
    ])
    
    return stage_tasks


def get_weather_impact_advice(weather_forecast, crop_type, growth_stage):
    """Get advice based on weather forecast for current growth stage"""
    
    if not weather_forecast or len(weather_forecast) == 0:
        return "No weather data available"
    
    next_day = weather_forecast[0]
    temp = next_day.get('temp_max', 30)
    rain = next_day.get('rain', 0)
    
    advice = []
    
    # Temperature advice
    if growth_stage in ['Flowering', 'Fruit Set'] and temp > 35:
        advice.append(f"⚠️ High temperature ({temp}°C) during {growth_stage} can reduce fruit set. Provide shade if possible.")
    elif growth_stage == 'Germination' and temp < 15:
        advice.append(f"❄️ Low temperature ({temp}°C) may slow germination. Consider using mulch.")
    elif temp > 35:
        advice.append(f"🌡️ High temperature expected ({temp}°C). Increase irrigation frequency.")
    
    # Rain advice
    if growth_stage in ['Ripening', 'Harvest'] and rain > 10:
        advice.append(f"☔ Rain expected ({rain}mm) during {growth_stage}. Consider early harvest if crop is ready.")
    elif rain > 20:
        advice.append(f"🌧️ Heavy rain expected ({rain}mm). Ensure proper drainage.")
    
    # Humidity advice
    humidity = next_day.get('humidity', 60)
    if humidity > 80 and growth_stage in ['Flowering', 'Fruit Set']:
        advice.append(f"💧 High humidity ({humidity}%) increases disease risk. Consider preventive spraying.")
    
    if not advice:
        advice.append(f"✅ Weather conditions are favorable for {growth_stage} stage.")
    
    return advice

    # ============================================
# CROP GROWTH TRACKING ROUTES
# ============================================

@app.route('/crop/start', methods=['POST'])
@login_required
def start_crop_session():
    """Start a new crop growing session"""
    try:
        data = request.json
        
        session = CropSession(
            user_id=current_user.id,
            crop_type=data.get('crop_type'),
            soil_type=data.get('soil_type'),
            sowing_date=datetime.strptime(data.get('sowing_date'), '%Y-%m-%d').date()
        )
        
        # Set initial stage
        session.current_day = 1
        session.current_stage = session.get_growth_stage(1)
        
        # Calculate expected harvest date
        duration = session.get_crop_duration()
        session.expected_harvest_date = session.sowing_date + timedelta(days=duration)
        
        db.session.add(session)
        db.session.commit()
        
        # Create first day entry
        daily_entry = DailyProgress(
            session_id=session.id,
            day_number=1,
            date=session.sowing_date
        )
        db.session.add(daily_entry)
        db.session.commit()
        
        # Get today's tasks
        tasks = get_daily_tasks(session.crop_type, session.current_stage, 1)
        
        return jsonify({
            'success': True,
            'session_id': session.id,
            'crop': session.crop_type,
            'sowing_date': session.sowing_date.strftime('%Y-%m-%d'),
            'expected_harvest': session.expected_harvest_date.strftime('%Y-%m-%d'),
            'current_day': session.current_day,
            'current_stage': session.current_stage,
            'progress': session.get_stage_progress(),
            'today_tasks': tasks
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/crop/status/<int:session_id>', methods=['GET'])
def get_crop_status(session_id):
    """Get current status of a crop session"""
    try:
        session = CropSession.query.get_or_404(session_id)
        
        # Calculate days since sowing
        today = date.today()
        days_passed = (today - session.sowing_date).days + 1
        
        if days_passed > session.current_day:
            # Update to current day
            session.current_day = min(days_passed, session.get_crop_duration())
            session.current_stage = session.get_growth_stage(session.current_day)
            db.session.commit()
        
        # Get today's tasks
        tasks = get_daily_tasks(session.crop_type, session.current_stage, session.current_day)
        
        # Get recent progress entries
        recent_entries = DailyProgress.query.filter_by(session_id=session_id)\
            .order_by(DailyProgress.day_number.desc()).limit(7).all()
        
        recent_data = []
        for entry in recent_entries:
            recent_data.append({
                'day': entry.day_number,
                'date': entry.date.strftime('%Y-%m-%d'),
                'tasks_completed': len(entry.get_tasks_list()),
                'notes': entry.notes[:100] if entry.notes else ''
            })
        
        return jsonify({
            'success': True,
            'session_id': session.id,
            'crop': session.crop_type,
            'soil_type': session.soil_type,
            'sowing_date': session.sowing_date.strftime('%Y-%m-%d'),
            'expected_harvest': session.expected_harvest_date.strftime('%Y-%m-%d'),
            'current_day': session.current_day,
            'current_stage': session.current_stage,
            'total_days': session.get_crop_duration(),
            'progress_percent': session.get_stage_progress(),
            'is_active': session.is_active,
            'today_tasks': tasks,
            'recent_activity': recent_data
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/crop/daily_update', methods=['POST'])
def update_daily_progress():
    """Record daily progress and complete tasks"""
    try:
        data = request.json
        session_id = data.get('session_id')
        day_number = data.get('day_number')
        
        session = CropSession.query.get_or_404(session_id)
        
        # Get or create daily entry
        daily_entry = DailyProgress.query.filter_by(
            session_id=session_id, 
            day_number=day_number
        ).first()
        
        if not daily_entry:
            daily_entry = DailyProgress(
                session_id=session_id,
                day_number=day_number,
                date=date.today()
            )
            db.session.add(daily_entry)
        
        # Update tasks completed
        if 'tasks_completed' in data:
            current_tasks = daily_entry.get_tasks_list()
            new_tasks = data.get('tasks_completed', [])
            all_tasks = list(set(current_tasks + new_tasks))
            daily_entry.tasks_completed = json.dumps(all_tasks)
        
        # Update measurements
        if 'plant_height_cm' in data:
            daily_entry.plant_height_cm = data['plant_height_cm']
        if 'soil_moisture_percent' in data:
            daily_entry.soil_moisture_percent = data['soil_moisture_percent']
        if 'leaf_count' in data:
            daily_entry.leaf_count = data['leaf_count']
        if 'notes' in data:
            daily_entry.notes = data['notes']
        if 'overall_health' in data:
            daily_entry.overall_health = data['overall_health']
        
        db.session.commit()
        
        # Check if all tasks for this stage are completed
        total_tasks = len(get_daily_tasks(session.crop_type, session.current_stage, day_number))
        completed_tasks = len(daily_entry.get_tasks_list())
        
        return jsonify({
            'success': True,
            'day': day_number,
            'tasks_completed': completed_tasks,
            'total_tasks': total_tasks,
            'completion_percent': round((completed_tasks / total_tasks) * 100, 1) if total_tasks > 0 else 100,
            'message': f"Day {day_number} progress saved!"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/crop/weather_integration/<int:session_id>', methods=['GET'])
def get_weather_for_crop(session_id):
    """Get weather advice integrated with crop growth stage"""
    try:
        session = CropSession.query.get_or_404(session_id)
        
        # Get location from query parameter or use default
        location = request.args.get('location', 'Mumbai')
        
        # Fetch weather forecast
        weather_result = weather_service.get_weather_by_city(location, 3)
        
        if 'error' in weather_result:
            return jsonify({'error': weather_result['error']}), 404
        
        # Get weather impact advice
        weather_advice = get_weather_impact_advice(
            weather_result['forecast'], 
            session.crop_type, 
            session.current_stage
        )
        
        return jsonify({
            'success': True,
            'crop': session.crop_type,
            'growth_stage': session.current_stage,
            'day': session.current_day,
            'weather_forecast': weather_result['forecast'][:3],
            'weather_advice': weather_advice,
            'irrigation_advice': weather_service.get_irrigation_advice(
                weather_result['forecast'], 
                session.crop_type
            )
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/crop/harvest/<int:session_id>', methods=['POST'])
def complete_harvest(session_id):
    """Mark crop session as harvested/completed"""
    try:
        session = CropSession.query.get_or_404(session_id)
        session.is_active = False
        session.current_stage = 'Harvest Complete'
        db.session.commit()
        
        # Get final yield estimate
        total_days = session.current_day
        expected_yield = {
            'Wheat': 3.5, 'Rice': 4.0, 'Maize': 5.0,
            'Cotton': 2.5, 'Potato': 25.0, 'Sugarcane': 70.0,
            'Tomato': 30.0
        }.get(session.crop_type, 4.5)
        
        return jsonify({
            'success': True,
            'message': f'{session.crop_type} harvest completed!',
            'total_days': total_days,
            'estimated_yield_tons_per_acre': expected_yield,
            'session_summary': {
                'crop': session.crop_type,
                'sowing_date': session.sowing_date.strftime('%Y-%m-%d'),
                'harvest_date': date.today().strftime('%Y-%m-%d'),
                'total_duration_days': total_days
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================
# RENDER FUNCTIONS
# ============================================

def render_login_page(error=None):
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Login - Smart Crop Advisory</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            * { box-sizing: border-box; }
            body { font-family: 'Segoe UI', Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); margin: 0; padding: 20px; min-height: 100vh; display: flex; justify-content: center; align-items: center; }
            .container { max-width: 450px; width: 100%; background: white; border-radius: 20px; padding: 40px; box-shadow: 0 20px 60px rgba(0,0,0,0.3); }
            h1 { color: #333; text-align: center; margin-bottom: 10px; }
            .subtitle { text-align: center; color: #666; margin-bottom: 30px; }
            .form-group { margin-bottom: 20px; }
            label { display: block; font-weight: bold; margin-bottom: 5px; color: #555; }
            input { width: 100%; padding: 12px; border: 1px solid #ddd; border-radius: 8px; font-size: 16px; }
            button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 12px; border: none; border-radius: 8px; font-size: 16px; cursor: pointer; width: 100%; margin-top: 10px; }
            button:hover { opacity: 0.9; }
            .error { color: red; text-align: center; margin-top: 10px; }
            .link { text-align: center; margin-top: 20px; }
            .link a { color: #667eea; text-decoration: none; }
            .toggle-btn { background: #f0f0f0; color: #333; margin-bottom: 20px; }
            .toggle-btn.active { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
            .btn-group { display: flex; gap: 10px; margin-bottom: 20px; }
            .btn-group button { flex: 1; margin-top: 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌾 Smart Crop Advisory</h1>
            <div class="subtitle">AI-Powered Farming Assistant</div>
            
            <div class="btn-group">
                <button id="loginBtn" class="toggle-btn active">Login</button>
                <button id="registerBtn" class="toggle-btn">Register</button>
            </div>
            
            <div id="loginForm">
                <form id="loginFormElement">
                    <div class="form-group"><label>Username</label><input type="text" id="loginUsername" required></div>
                    <div class="form-group"><label>Password</label><input type="password" id="loginPassword" required></div>
                    <button type="submit">Login</button>
                </form>
            </div>
            
            <div id="registerForm" style="display: none;">
                <form id="registerFormElement">
                    <div class="form-group"><label>Full Name</label><input type="text" id="regFullName"></div>
                    <div class="form-group"><label>Username *</label><input type="text" id="regUsername" required></div>
                    <div class="form-group"><label>Email *</label><input type="email" id="regEmail" required></div>
                    <div class="form-group"><label>Password *</label><input type="password" id="regPassword" required></div>
                    <div class="form-group"><label>Confirm Password *</label><input type="password" id="regConfirmPassword" required></div>
                    <div class="form-group"><label>Phone</label><input type="tel" id="regPhone"></div>
                    <div class="form-group"><label>Village</label><input type="text" id="regVillage"></div>
                    <div class="form-group"><label>District</label><input type="text" id="regDistrict"></div>
                    <div class="form-group"><label>State</label><input type="text" id="regState"></div>
                    <button type="submit">Register</button>
                </form>
            </div>
            
            <div id="errorMsg" class="error">''' + (error or '') + '''</div>
        </div>

        <script>
            const loginBtn = document.getElementById('loginBtn');
            const registerBtn = document.getElementById('registerBtn');
            const loginDiv = document.getElementById('loginForm');
            const registerDiv = document.getElementById('registerForm');
            
            loginBtn.onclick = () => {
                loginBtn.classList.add('active');
                registerBtn.classList.remove('active');
                loginDiv.style.display = 'block';
                registerDiv.style.display = 'none';
                document.getElementById('errorMsg').innerHTML = '';
            };
            
            registerBtn.onclick = () => {
                registerBtn.classList.add('active');
                loginBtn.classList.remove('active');
                registerDiv.style.display = 'block';
                loginDiv.style.display = 'none';
                document.getElementById('errorMsg').innerHTML = '';
            };
            
            document.getElementById('loginFormElement').onsubmit = async (e) => {
                e.preventDefault();
                const response = await fetch('/login', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        username: document.getElementById('loginUsername').value,
                        password: document.getElementById('loginPassword').value
                    })
                });
                const data = await response.json();
                if (data.success) window.location.href = data.redirect;
                else document.getElementById('errorMsg').innerHTML = data.error;
            };
            
            document.getElementById('registerFormElement').onsubmit = async (e) => {
                e.preventDefault();
                const pwd = document.getElementById('regPassword').value;
                const confirm = document.getElementById('regConfirmPassword').value;
                if (pwd !== confirm) {
                    document.getElementById('errorMsg').innerHTML = 'Passwords do not match';
                    return;
                }
                const response = await fetch('/register', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        username: document.getElementById('regUsername').value,
                        email: document.getElementById('regEmail').value,
                        password: pwd,
                        full_name: document.getElementById('regFullName').value,
                        phone: document.getElementById('regPhone').value,
                        village: document.getElementById('regVillage').value,
                        district: document.getElementById('regDistrict').value,
                        state: document.getElementById('regState').value
                    })
                });
                const data = await response.json();
                if (data.success) window.location.href = data.redirect;
                else document.getElementById('errorMsg').innerHTML = data.error;
            };
        </script>
    </body>
    </html>
    '''

def render_dashboard_page():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dashboard - Smart Crop Advisory</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            * { box-sizing: border-box; }
            body { font-family: 'Segoe UI', Arial, sans-serif; background: #f5f5f5; margin: 0; padding: 20px; }
            .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px 20px; border-radius: 10px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: center; }
            .logout-btn { background: rgba(255,255,255,0.2); padding: 8px 16px; border-radius: 8px; text-decoration: none; color: white; }
            .container { max-width: 1200px; margin: 0 auto; }
            h2 { color: #333; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-top: 20px; }
            .card { background: white; border-radius: 15px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .card h3 { margin-top: 0; color: #667eea; }
            button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 10px 20px; border: none; border-radius: 8px; cursor: pointer; }
            .session-item { padding: 10px; border-bottom: 1px solid #eee; margin-bottom: 10px; }
            .progress-bar { background: #e0e0e0; border-radius: 10px; height: 10px; margin-top: 5px; }
            .progress-fill { background: #4CAF50; height: 10px; border-radius: 10px; width: 0%; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🌾 Smart Crop Advisory</h1>
                <a href="/logout" class="logout-btn">Logout</a>
            </div>
            
            <div class="grid">
                <div class="card">
                    <h3>🌱 Active Crop Sessions</h3>
                    <div id="activeSessions">Loading...</div>
                    <button onclick="window.location.href='/'">+ Start New Crop</button>
                </div>
                
                <div class="card">
                    <h3>✅ Completed Sessions</h3>
                    <div id="completedSessions">Loading...</div>
                </div>
                
                <div class="card">
                    <h3>🌤️ Today's Weather</h3>
                    <div id="weatherWidget">Enter location in main page</div>
                </div>
            </div>
        </div>
        
        <script>
            async function loadSessions() {
                const response = await fetch('/api/user/sessions');
                const data = await response.json();
                
                let activeHtml = '';
                for (const session of data.active_sessions) {
                    activeHtml += `
                        <div class="session-item">
                            <strong>${session.crop}</strong> - Day ${session.current_day}<br>
                            Stage: ${session.current_stage}<br>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: ${session.progress}%"></div>
                            </div>
                            <button onclick="window.location.href='/?session=${session.id}'" style="margin-top: 10px; padding: 5px 10px; font-size: 12px;">View Details</button>
                        </div>
                    `;
                }
                if (data.active_sessions.length === 0) activeHtml = '<p>No active sessions. Start a new crop!</p>';
                document.getElementById('activeSessions').innerHTML = activeHtml;
                
                let completedHtml = '';
                for (const session of data.completed_sessions.slice(0, 5)) {
                    completedHtml += `
                        <div class="session-item">
                            <strong>${session.crop}</strong><br>
                            Sowed: ${session.sowing_date}<br>
                            Harvested: ${session.harvest_date}
                        </div>
                    `;
                }
                if (data.completed_sessions.length === 0) completedHtml = '<p>No completed sessions yet.</p>';
                document.getElementById('completedSessions').innerHTML = completedHtml;
            }
            
            loadSessions();
        </script>
    </body>
    </html>
    '''

def render_profile_page():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Profile - Smart Crop Advisory</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            * { box-sizing: border-box; }
            body { font-family: 'Segoe UI', Arial, sans-serif; background: #f5f5f5; margin: 0; padding: 20px; }
            .container { max-width: 600px; margin: 0 auto; background: white; border-radius: 20px; padding: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; text-align: center; }
            .form-group { margin-bottom: 20px; }
            label { display: block; font-weight: bold; margin-bottom: 5px; color: #555; }
            input { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 8px; }
            button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 12px; border: none; border-radius: 8px; cursor: pointer; width: 100%; margin-top: 10px; }
            .back-btn { background: #6c757d; margin-top: 10px; }
            .success { color: green; text-align: center; margin-top: 10px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>👤 My Profile</h1>
            <form id="profileForm">
                <div class="form-group"><label>Full Name</label><input type="text" id="fullName" value="{{ current_user.full_name }}"></div>
                <div class="form-group"><label>Phone</label><input type="tel" id="phone" value="{{ current_user.phone }}"></div>
                <div class="form-group"><label>Village</label><input type="text" id="village" value="{{ current_user.village }}"></div>
                <div class="form-group"><label>District</label><input type="text" id="district" value="{{ current_user.district }}"></div>
                <div class="form-group"><label>State</label><input type="text" id="state" value="{{ current_user.state }}"></div>
                <div class="form-group"><label>New Password (optional)</label><input type="password" id="newPassword"></div>
                <button type="submit">Update Profile</button>
            </form>
            <button class="back-btn" onclick="window.location.href='/dashboard'">Back to Dashboard</button>
            <div id="message" class="success"></div>
        </div>
        
        <script>
            document.getElementById('profileForm').onsubmit = async (e) => {
                e.preventDefault();
                const response = await fetch('/profile', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        full_name: document.getElementById('fullName').value,
                        phone: document.getElementById('phone').value,
                        village: document.getElementById('village').value,
                        district: document.getElementById('district').value,
                        state: document.getElementById('state').value,
                        new_password: document.getElementById('newPassword').value
                    })
                });
                const data = await response.json();
                if (data.success) {
                    document.getElementById('message').innerHTML = data.message;
                    setTimeout(() => document.getElementById('message').innerHTML = '', 3000);
                }
            };
        </script>
    </body>
    </html>
    '''

# ============================================
# PEST DETECTION ROUTE
# ============================================

@app.route('/detect_pest', methods=['POST'])
def detect_pest():
    """Detect pests from uploaded image"""
    try:
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image uploaded'}), 400
        
        image = request.files['image']
        
        # Check if file is empty
        if image.filename == '':
            return jsonify({'success': False, 'error': 'Empty filename'}), 400
        
        # Read image bytes
        image_bytes = image.read()
        
        # Check if pest detector is available
        if pest_detector is None:
            return jsonify({
                'success': True,
                'pest': 'Pest detector not available',
                'confidence': 0,
                'treatment': 'Please train the pest detection model first',
                'is_pest': False,
                'note': 'Mock response - train model for real predictions'
            })
        
        # Make prediction
        result = pest_detector.predict(image_bytes)
        
        return jsonify({
            'success': result.get('success', True),
            'pest': result.get('pest', 'Unknown'),
            'confidence': result.get('confidence', 0),
            'treatment': result.get('treatment', 'Consult local expert'),
            'is_pest': result.get('is_pest', False)
        })
    
    except Exception as e:
        print(f"❌ Pest detection error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# RUN THE APP
# ============================================

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🌾 SMART CROP ADVISORY SYSTEM")
    print("=" * 50)
    print("📍 Open in browser: http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)