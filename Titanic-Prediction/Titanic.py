# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ===============================
# 2. Load Dataset
# ===============================
data = pd.read_csv("D:/CODSOFT/Titanic-Dataset.csv")

print("First 5 rows:\n", data.head())
print("\nDataset Info:\n")
print(data.info())


# ===============================
# 3. Data Cleaning
# ===============================
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# Drop Cabin (too many missing values)
data.drop(columns=['Cabin'], inplace=True)

# Drop unnecessary columns
data.drop(columns=['Name', 'Ticket', 'PassengerId'], inplace=True)


# ===============================
# 4. Feature Engineering (Unique part ⭐)
# ===============================

# Create Family Size
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

# Create IsAlone feature
data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

# Drop old columns
data.drop(columns=['SibSp', 'Parch'], inplace=True)


# ===============================
# 5. Encode Categorical Data
# ===============================
encoder = LabelEncoder()

data['Sex'] = encoder.fit_transform(data['Sex'])
data['Embarked'] = encoder.fit_transform(data['Embarked'])


# ===============================
# 6. Split Data
# ===============================
X = data.drop('Survived', axis=1)
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===============================
# 7. Train Model
# ===============================
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=6,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)


# ===============================
# 8. Predictions
# ===============================
y_pred = model.predict(X_test)


# ===============================
# 9. Evaluation
# ===============================
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ===============================
# 10. Feature Importance (Bonus ⭐)
# ===============================
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print("\nFeature Importance:\n", importance)