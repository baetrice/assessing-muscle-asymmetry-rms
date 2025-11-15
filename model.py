import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Step 1: Load the Dataset
data_path = r'C:\Users\Rares\PycharmProjects\PythonProject\Proiect TB\asymmetry_results.csv'
data = pd.read_csv(data_path)

print(data.head())

# Step 2: Data Preprocessing
# Features and target
X = data[['RMS Left', 'RMS Right', 'ISEMG Left', 'ISEMG Right', 'AIEMG Left', 'AIEMG Right']]
#X = data[['RMS Left', 'RMS Right', 'ISEMG Left', 'ISEMG Right']]
#X = data[['RMS Left', 'RMS Right', 'AIEMG Left', 'AIEMG Right']]
#X = data[['RMS Left', 'RMS Right']]
y = data['Class']

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Dataset Splitting
X_train, X_test, y_train, y_test = train_test_split(
                            X_scaled, y, test_size=0.2,
                            random_state=42, stratify=y)

# Apply SMOTE to address class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Step 4: Model Training
# Define models to compare
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Support Vector Machine": SVC(probability=True, random_state=42)
}

results = {}

# Train and evaluate each mosdel
for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    # Hyperparameter tuning using GridSearchCV
    if model_name == "Random Forest":
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }
    elif model_name == "Gradient Boosting":
        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 10]
        }
    elif model_name == "Support Vector Machine":
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf']
        }

    grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy')
    grid_search.fit(X_train_resampled, y_train_resampled)
    best_model = grid_search.best_estimator_
    
    print(f"Best Parameters for {model_name}: {grid_search.best_params_}")

    # Cross-validation
    cv_scores = cross_val_score(best_model, X_scaled, y, cv=3)
    mean_cv_score = np.mean(cv_scores)
    print(f"Cross-Validation Accuracy for {model_name}: {mean_cv_score:.4f}")

    # Predict on test set
    y_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy for {model_name}: {test_accuracy:.4f}")

    # Modified classification report with zero_division parameter set to 0
    class_report = classification_report(y_test, y_pred, zero_division=0)

    # Save results
    results[model_name] = {
        "best_model": best_model,
        "cv_score": mean_cv_score,
        "test_accuracy": test_accuracy,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": class_report
    }

# Step 5: Plot Results
plt.figure(figsize=(10, 6))
model_names = list(results.keys())
cv_scores = [results[model]["cv_score"] for model in model_names]
test_accuracies = [results[model]["test_accuracy"] for model in model_names]

# Plot cross-validation and test accuracy
x = np.arange(len(model_names))
plt.bar(x - 0.2, cv_scores, width=0.4, label='Cross-Validation Accuracy')
plt.bar(x + 0.2, test_accuracies, width=0.4, label='Test Accuracy')

for i, v in enumerate(cv_scores):
    plt.text(x[i] - 0.2, v + 0.01, f"{v:.2f}", ha='center')
for i, v in enumerate(test_accuracies):
    plt.text(x[i] + 0.2, v + 0.01, f"{v:.2f}", ha='center')

plt.xticks(x, model_names)
plt.ylabel('Accuracy')
plt.title('Model Comparison')
plt.legend()
plt.tight_layout()
plt.show()

# Print detailed metrics
for model_name, result in results.items():
    print(f"\n{model_name}:")
    print(f"Confusion Matrix:\n{result['confusion_matrix']}")
    print(f"Classification Report:\n{result['classification_report']}")
