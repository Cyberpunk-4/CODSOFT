# =========================================
# 1. Import Libraries
# =========================================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


# =========================================
# 2. Load Dataset
# =========================================
data = pd.read_csv("D:/CODSOFT/creditcard.csv")

print("Shape:", data.shape)
print(data['Class'].value_counts())  # Check imbalance


# =========================================
# 3. Feature Scaling
# =========================================
# Scale Amount (important feature)
scaler = StandardScaler()
data['Amount_scaled'] = scaler.fit_transform(data[['Amount']])

# Drop original Amount & Time (optional)
data = data.drop(['Amount', 'Time'], axis=1)


# =========================================
# 4. Split Features & Target
# =========================================
X = data.drop('Class', axis=1)
y = data['Class']


# =========================================
# 5. Train-Test Split (Stratified ⭐)
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# =========================================
# 6. Handle Class Imbalance (Undersampling)
# =========================================
# Combine X_train + y_train
train_data = pd.concat([X_train, y_train], axis=1)

fraud = train_data[train_data['Class'] == 1]
normal = train_data[train_data['Class'] == 0]

# Undersample normal transactions
normal_sample = normal.sample(len(fraud), random_state=42)

balanced_data = pd.concat([fraud, normal_sample])

X_train_bal = balanced_data.drop('Class', axis=1)
y_train_bal = balanced_data['Class']

print("\nBalanced Class Distribution:\n", y_train_bal.value_counts())


# =========================================
# 7. Train Models
# =========================================

# --- Logistic Regression ---
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_bal, y_train_bal)

# --- Random Forest ---
rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=8,
    random_state=42
)
rf_model.fit(X_train_bal, y_train_bal)


# =========================================
# 8. Predictions
# =========================================
y_pred_log = log_model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)


# =========================================
# 9. Evaluation Function
# =========================================
def evaluate_model(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))
    print("ROC-AUC Score:", roc_auc_score(y_true, y_pred))


# Evaluate both models
evaluate_model("Logistic Regression", y_test, y_pred_log)
evaluate_model("Random Forest", y_test, y_pred_rf)