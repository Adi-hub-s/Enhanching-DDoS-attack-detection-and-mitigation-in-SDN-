import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve, confusion_matrix
from sklearn.multiclass import OneVsRestClassifier

# Load datasets
folder_path = "./InSDN_DatasetCSV"
df1 = pd.read_csv("./InSDN_DatasetCSV/metasploitable-2.csv")
df2 = pd.read_csv("./InSDN_DatasetCSV/Normal_data.csv")
df3 = pd.read_csv("./InSDN_DatasetCSV/OVS.csv")

# Combine all datasets
df_combined = pd.concat([df1, df2, df3], ignore_index=True)
print(f"Combined dataset shape: {df_combined.shape}")

# Check label distribution
print("\nOriginal Label distribution:")
print(df_combined['Label'].value_counts())

# Drop unnecessary columns
columns_to_drop = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp']
df_clean = df_combined.drop(columns=columns_to_drop, errors='ignore')

# Handle infinite and NaN values
df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

# Define the attack mapping according to your requirements
attack_mapping = {
    'BFA': 0,
    'BOTNET': 1,
    'DDoS': 2,
    'DDoS ': 3,  # Note the space - keeping as separate class as in your data
    'DoS': 4,
    'Normal': 5,
    'Probe': 6,
    'U2R': 7,
    'Web-Attack': 8
}

# Map labels to numerical values
df_clean['Label_Encoded'] = df_clean['Label'].map(attack_mapping)

# Check for any unmapped labels
unmapped = df_clean[df_clean['Label_Encoded'].isna()]['Label'].unique()
if len(unmapped) > 0:
    print(f"Warning: Unmapped labels found: {unmapped}")
    # Drop rows with unmapped labels for clean training
    df_clean = df_clean.dropna(subset=['Label_Encoded'])

# Convert to integer
df_clean['Label_Encoded'] = df_clean['Label_Encoded'].astype(int)

print("\nEncoded Label distribution:")
print(df_clean['Label_Encoded'].value_counts().sort_index())

# Show label mapping
print("\nLabel encoding mapping:")
for label, code in attack_mapping.items():
    count = len(df_clean[df_clean['Label_Encoded'] == code])
    print(f"{label} ({code}): {count} samples")

# Prepare features and target
X = df_clean.drop(['Label', 'Label_Encoded'], axis=1)
y = df_clean['Label_Encoded']

# Convert all features to numeric and handle any remaining non-numeric columns
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(X.median())

print(f"\nFeatures shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts().sort_index()}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Define models for multi-class classification
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric='mlogloss')
}

# Train and evaluate models
results = {}
best_accuracy = 0
best_model_name = None
best_model = None

plt.figure(figsize=(20, 15))

for i, (name, model) in enumerate(models.items(), 1):
    print(f"\n{'='*50}")
    print(f"Training {name}")
    print(f"{'='*50}")
    
    try:
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # For multi-class ROC AUC, we use One-vs-Rest
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')
        else:
            roc_auc = 0  # Some models like KNN might not have predict_proba
        
        results[name] = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'model': model
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        
        # Update best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
            best_model = model
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=[k for k in attack_mapping.keys()]))
        
        # Confusion Matrix
        plt.subplot(3, 3, i)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[k for k in attack_mapping.keys()],
                   yticklabels=[k for k in attack_mapping.keys()])
        plt.title(f'{name} - Accuracy: {accuracy:.4f}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
    except Exception as e:
        print(f"Error training {name}: {str(e)}")
        results[name] = {
            'accuracy': 0,
            'roc_auc': 0,
            'model': None
        }

plt.tight_layout()
plt.show()

# Create ensemble with best performing models
print(f"\n{'='*50}")
print("Training Ensemble Model")
print(f"{'='*50}")

# Use top 3 models for ensemble based on accuracy
top_models = sorted([(name, results[name]['accuracy']) for name in results], 
                   key=lambda x: x[1], reverse=True)[:3]

ensemble_models = []
for name, acc in top_models:
    if results[name]['model'] is not None:
        ensemble_models.append((name, results[name]['model']))

if ensemble_models:
    ensemble = VotingClassifier(estimators=ensemble_models, voting='soft')
    ensemble.fit(X_train, y_train)
    
    # Predictions
    y_pred_ensemble = ensemble.predict(X_test)
    accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
    
    print(f"Ensemble Accuracy: {accuracy_ensemble:.4f}")
    print(f"Ensemble Models: {[name for name, _ in ensemble_models]}")
    print(f"\nEnsemble Classification Report:")
    print(classification_report(y_test, y_pred_ensemble, target_names=[k for k in attack_mapping.keys()]))
    
    # Update best model if ensemble performs better
    if accuracy_ensemble > best_accuracy:
        best_accuracy = accuracy_ensemble
        best_model_name = "Ensemble"
        best_model = ensemble

# Save the best model
if best_model is not None:
    model_filename = f"best_attack_detection_model.pkl"
    joblib.dump(best_model, model_filename)
    
    # Also save the label mapping and feature names
    model_info = {
        'attack_mapping': attack_mapping,
        'feature_names': X.columns.tolist(),
        'best_accuracy': best_accuracy
    }
    joblib.dump(model_info, 'model_info.pkl')
    
    print(f"\n{'='*50}")
    print(f"BEST MODEL SAVED: {best_model_name}")
    print(f"Best Accuracy: {best_accuracy:.4f}")
    print(f"Model saved as: {model_filename}")
    print(f"{'='*50}")

# Display final results comparison
print(f"\n{'='*60}")
print("FINAL MODEL COMPARISON")
print(f"{'='*60}")

results_df = pd.DataFrame.from_dict(results, orient='index')
results_df = results_df.sort_values('accuracy', ascending=False)
print(results_df[['accuracy', 'roc_auc']])

# Plot feature importance for tree-based models
if best_model_name in ["Random Forest", "XGBoost", "Gradient Boosting", "Decision Tree"]:
    plt.figure(figsize=(12, 8))
    
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(20)
        
        plt.barh(feature_importance['feature'], feature_importance['importance'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top 20 Feature Importance - {best_model_name}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

# Function to predict new samples
def predict_attack(model, features, model_info):
    """Predict attack type for new samples"""
    prediction = model.predict(features)
    prediction_proba = model.predict_proba(features) if hasattr(model, 'predict_proba') else None
    
    results = []
    for i, pred in enumerate(prediction):
        attack_type = [k for k, v in model_info['attack_mapping'].items() if v == pred][0]
        result = {'predicted_class': pred, 'predicted_attack': attack_type}
        
        if prediction_proba is not None:
            result['confidence'] = prediction_proba[i][pred]
            # Get probabilities for all classes
            for attack_name, class_code in model_info['attack_mapping'].items():
                result[f'prob_{attack_name}'] = prediction_proba[i][class_code]
        
        results.append(result)
    
    return pd.DataFrame(results)

# Example of how to use the saved model
print(f"\n{'='*50}")
print("MODEL USAGE EXAMPLE")
print(f"{'='*50}")
print("To load and use the saved model:")
print("""
# Load the model and info
model = joblib.load('best_attack_detection_model.pkl')
model_info = joblib.load('model_info.pkl')

# Prepare new data (same features as training)
# new_data = ...  # Your new feature data

# Make predictions
predictions = predict_attack(model, new_data, model_info)
print(predictions)
""")