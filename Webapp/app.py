from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, Email, Length
from flask_wtf import FlaskForm
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import os
from datetime import datetime
import lime
import lime.lime_tabular
from sklearn.preprocessing import LabelEncoder


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load the trained model and info
try:
    model = joblib.load('best_attack_detection_model.pkl')
    model_info = joblib.load('model_info.pkl')
    attack_mapping = model_info['attack_mapping']
    feature_names = model_info['feature_names']
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    model_info = None
    attack_mapping = {}
    feature_names = []

# User Model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Forms
class RegistrationForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=4, max=20)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    submit = SubmitField('Register')

class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')

class PredictionForm(FlaskForm):
    # We'll dynamically create fields based on feature names
    submit = SubmitField('Predict Attack')

# Routes
@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    form = RegistrationForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user:
            flash('Username already exists!', 'danger')
            return redirect(url_for('register'))
        
        user = User.query.filter_by(email=form.email.data).first()
        if user:
            flash('Email already registered!', 'danger')
            return redirect(url_for('register'))
        
        new_user = User(username=form.username.data, email=form.email.data)
        new_user.set_password(form.password.data)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            next_page = request.args.get('next')
            return redirect(next_page) if next_page else redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password!', 'danger')
    
    return render_template('login.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out!', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=current_user.username)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if model is None:
        flash('Model not loaded! Please contact administrator.', 'danger')
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        try:
            # Get form data
            feature_data = {}
            for feature in feature_names:
                value = request.form.get(feature, '0')
                try:
                    feature_data[feature] = float(value)
                except ValueError:
                    feature_data[feature] = 0.0
            
            # Create DataFrame
            input_df = pd.DataFrame([feature_data])
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            print("prediction==",prediction)
            probability = model.predict_proba(input_df)[0]
            
            # Get attack type name
            attack_type = [k for k, v in attack_mapping.items() if v == prediction][0]
            
            # Get probabilities for all classes - CONVERT TO NATIVE PYTHON TYPES
            prob_dict = {}
            for attack_name, class_code in attack_mapping.items():
                # Convert numpy float to native Python float
                prob_dict[attack_name] = float(probability[class_code])
            
            # Generate SHAP explanation
            
            
            # Store results in session - CONVERT ALL NUMPY TYPES TO NATIVE PYTHON TYPES
            session['prediction_result'] = {
                'attack_type': attack_type,
                'prediction_code': int(prediction),  # Convert numpy int to Python int
                'probabilities': prob_dict,  # Already converted above
               
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            return redirect(url_for('results'))
            
        except Exception as e:
            flash(f'Prediction error: {str(e)}', 'danger')
    
    return render_template('predict.html', feature_names=feature_names[:20])  # Show first 20 features for form

@app.route('/results')
@login_required
def results():
    result = session.get('prediction_result')
    if not result:
        flash('No prediction results found!', 'warning')
        return redirect(url_for('predict'))
    
    return render_template('results.html', result=result, attack_mapping=attack_mapping)

@app.route('/batch_predict', methods=['POST'])
@login_required
def batch_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    try:
        # Read CSV file
        df = pd.read_csv(file)
        
        # Ensure all required features are present
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0  # Fill missing features with 0
        
        # Select only the required features in correct order
        df = df[feature_names]
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)
        
        # Prepare results - CONVERT ALL NUMPY TYPES TO NATIVE PYTHON TYPES
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            attack_type = [k for k, v in attack_mapping.items() if v == pred][0]
            max_prob = prob[pred]
            results.append({
                'id': i + 1,
                'attack_type': attack_type,
                'prediction_code': int(pred),  # Convert numpy int to Python int
                'confidence': float(max_prob),  # Convert numpy float to Python float
                'probabilities': {k: float(v) for k, v in zip(attack_mapping.keys(), prob)}  # Convert all floats
            })
        
        return jsonify({
            'success': True,
            'results': results,
            'total_predictions': len(results)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/profile')
@login_required
def profile():
    return render_template('profile.html', user=current_user)
def generate_lime_plot(input_df):
    """Generate LIME explanation plot as fallback"""
    try:
        print("Generating LIME explanation...")
        
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.random.random((100, len(feature_names))),  # Dummy data
            feature_names=feature_names,
            class_names=list(attack_mapping.keys()),
            mode='classification'
        )
        
        # Explain the instance
        exp = explainer.explain_instance(
            input_df.iloc[0].values, 
            model.predict_proba, 
            num_features=10
        )
        
        # Create plot
        plt.figure(figsize=(10, 6))
        exp.as_pyplot_figure()
        plt.tight_layout()
        
        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        print("LIME plot generated successfully")
        return f"data:image/png;base64,{plot_url}"
        
    except Exception as e:
        print(f"LIME Error: {e}")
        return None
def generate_shap_plot(input_df):
    """Generate SHAP explanation plot"""
    try:
        # Initialize SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)
        
        # Create plot
        plt.figure(figsize=(10, 8))
        
        # For multi-class, we show the explanation for the predicted class
        pred_class = int(model.predict(input_df)[0])  # Convert to native Python int
        
        # Get the attack type name for the predicted class
        attack_type_name = [k for k, v in attack_mapping.items() if v == pred_class][0]
        
        if len(shap_values) > 1:  # Multi-class
            shap_df = pd.DataFrame({
                'features': feature_names,
                'shap_values': shap_values[pred_class][0]
            })
        else:  # Binary classification
            shap_df = pd.DataFrame({
                'features': feature_names,
                'shap_values': shap_values[0]
            })
        
        # Sort by absolute SHAP value and take top 15
        shap_df['abs'] = np.abs(shap_df['shap_values'])
        shap_df = shap_df.sort_values('abs', ascending=False).head(15)
        
        # Create horizontal bar plot
        plt.figure(figsize=(10, 8))
        colors = ['red' if x < 0 else 'blue' for x in shap_df['shap_values']]
        plt.barh(shap_df['features'], shap_df['shap_values'], color=colors)
        plt.xlabel('SHAP Value (Impact on Model Output)')
        plt.title(f'SHAP Explanation for {attack_type_name} Prediction')
        plt.tight_layout()
        
        # Convert plot to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return f"data:image/png;base64,{plot_url}"
        
    except Exception as e:
        print(f"SHAP Error: {e}")
        return None

# Initialize database
# Add this right after your model loading code, around line 30-40
@app.context_processor
def inject_global_variables():
    """Make important variables available to all templates"""
    return dict(
        attack_mapping=attack_mapping,
        feature_names=feature_names,
        model_loaded=model is not None
    )
def create_tables():
    with app.app_context():
        db.create_all()
if __name__ == '__main__':
    create_tables()
    app.run(debug=True, host='0.0.0.0', port=5000)