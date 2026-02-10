import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, RocCurveDisplay
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import os
import pandas as pd
folder_path = "./InSDN_DatasetCSV"

# List files inside that folder to find the CSV file name
print("Files in subfolder:", os.listdir(folder_path))
csv_file_path = os.path.join(folder_path, 'filename.csv')

# Load the CSV into a pandas DataFrame
df1 = pd.read_csv("./InSDN_DatasetCSV/metasploitable-2.csv")
csv_file_path = os.path.join(folder_path, 'filename.csv')

# Load the CSV into a pandas DataFrame
df2 = pd.read_csv("./InSDN_DatasetCSV/Normal_data.csv")
csv_file_path = os.path.join(folder_path, 'filename.csv')

# Load the CSV into a pandas DataFrame
df3 = pd.read_csv("./InSDN_DatasetCSV/OVS.csv")
df_combined = pd.concat([df1, df2, df3], ignore_index=True)
print(f"Combined dataset shape: {df_combined.shape}")
print(f"Label distribution:\n{df_combined['Label'].value_counts()}")
# Combine all datasets
df_combined = pd.concat([df1, df2, df3], ignore_index=True)
print(f"Combined dataset shape: {df_combined.shape}")

# Check label distribution
print("\nLabel distribution:")
print(df_combined['Label'].value_counts())

# Drop unnecessary columns
columns_to_drop = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp']
df_clean = df_combined.drop(columns=columns_to_drop, errors='ignore')

# Handle infinite and NaN values
df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

# Convert categorical labels to numeric using LabelEncoder
label_encoder = LabelEncoder()
df_clean['Label_Encoded'] = label_encoder.fit_transform(df_clean['Label'])

# Create binary classification (Normal vs Attack)
df_clean['Label_Binary'] = df_clean['Label'].apply(lambda x: 0 if x == 'Normal' else 1)

# Show encoding mapping
print("\nLabel encoding mapping:")
for i, label in enumerate(label_encoder.classes_):
    print(f"{label}: {i}")

# Prepare features and target
X = df_clean.drop(['Label', 'Label_Encoded', 'Label_Binary'], axis=1)
y = df_clean['Label_Binary']

# Convert all features to numeric
X = X.select_dtypes(include=[np.number])

print(f"\nFeatures shape: {X.shape}")
print(f"Target distribution: {np.bincount(y)}")
#Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
from sklearn.naive_bayes import GaussianNB

# Define models (SVM removed, Naive Bayes added)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss')
}

# Train and evaluate models
results = {}
plt.figure(figsize=(15, 12))

for i, (name, model) in enumerate(models.items(), 1):
    print(f"\n{'='*50}")
    print(f"Training {name}")
    print(f"{'='*50}")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results[name] = {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'model': model
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC Curve
    plt.subplot(3, 3, i)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{name}')
    plt.legend()

plt.tight_layout()
plt.show()

# Create ensemble with XGBoost, LightGBM, and CatBoost
ensemble_models = [
    ('xgb', XGBClassifier(random_state=42, eval_metric='logloss')),
    ('lgb', LGBMClassifier(random_state=42, verbose=-1)),
    ('cat', CatBoostClassifier(random_state=42, verbose=False))
]

ensemble = VotingClassifier(estimators=ensemble_models, voting='soft')

print(f"\n{'='*50}")
print("Training Ensemble (XGBoost + LightGBM + CatBoost)")
print(f"{'='*50}")

# Train ensemble
ensemble.fit(X_train, y_train)

# Predictions
y_pred_ensemble = ensemble.predict(X_test)
y_prob_ensemble = ensemble.predict_proba(X_test)[:, 1]

# Metrics
accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
roc_auc_ensemble = roc_auc_score(y_test, y_prob_ensemble)

print(f"Ensemble Accuracy: {accuracy_ensemble:.4f}")
print(f"Ensemble ROC AUC: {roc_auc_ensemble:.4f}")
print(f"\nEnsemble Classification Report:")
print(classification_report(y_test, y_pred_ensemble))

# Plot ensemble ROC
plt.figure(figsize=(8, 6))
fpr, tpr, _ = roc_curve(y_test, y_prob_ensemble)
plt.plot(fpr, tpr, label=f'Ensemble AUC = {roc_auc_ensemble:.4f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Ensemble ROC Curve')
plt.legend()
plt.show()