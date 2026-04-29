# =========================================
# 1. Import Libraries
# =========================================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# =========================================
# 2. Load Dataset
# =========================================
data = pd.read_csv(r"D:\CODSOFT\IMDb Movies India.csv", encoding='latin1')

print("First 5 rows:\n", data.head())
print("\nDataset Info:\n")
print(data.info())


# =========================================
# 3. Data Cleaning
# =========================================

# Drop rows where Rating is missing
data = data.dropna(subset=['Rating'])

# Fill categorical missing values
data['Genre'] = data['Genre'].fillna("Unknown")
data['Director'] = data['Director'].fillna("Unknown")
data['Actor 1'] = data['Actor 1'].fillna("Unknown")
data['Actor 2'] = data['Actor 2'].fillna("")
data['Actor 3'] = data['Actor 3'].fillna("")


# =========================================
# 4. Feature Engineering (Improved ⭐)
# =========================================

# --- Clean Year (extract only numbers like 2019) ---
data['Year'] = data['Year'].astype(str).str.extract(r'(\d{4})')
data['Year'] = pd.to_numeric(data['Year'], errors='coerce')

# Create MovieAge
data['MovieAge'] = 2026 - data['Year']
data['MovieAge'] = data['MovieAge'].fillna(data['MovieAge'].median())


# --- Clean Duration ("120 min" → 120) ---
data['Duration'] = data['Duration'].astype(str).str.replace(' min', '', regex=False)
data['Duration'] = pd.to_numeric(data['Duration'], errors='coerce')

if data['Duration'].notnull().sum() > 0:
    data['Duration'] = data['Duration'].fillna(data['Duration'].median())
else:
    data['Duration'] = data['Duration'].fillna(120)


# --- Clean Votes ("1,234" → 1234) ---
data['Votes'] = data['Votes'].astype(str).str.replace(',', '', regex=False)
data['Votes'] = pd.to_numeric(data['Votes'], errors='coerce')

if data['Votes'].notnull().sum() > 0:
    data['Votes'] = data['Votes'].fillna(data['Votes'].median())
else:
    data['Votes'] = data['Votes'].fillna(1000)


# --- Combine Actors (better than single actor) ---
data['Actors'] = data['Actor 1'] + " " + data['Actor 2'] + " " + data['Actor 3']


# =========================================
# 5. Encoding
# =========================================
encoder = LabelEncoder()

data['Genre'] = encoder.fit_transform(data['Genre'])
data['Director'] = encoder.fit_transform(data['Director'])
data['Actors'] = encoder.fit_transform(data['Actors'])


# =========================================
# 6. Feature Selection
# =========================================
features = ['Genre', 'Director', 'Actors', 'Duration', 'Votes', 'MovieAge']

X = data[features]
y = data['Rating']


# =========================================
# 7. Train-Test Split
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================================
# 8. Train Model
# =========================================
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=4,
    random_state=42
)

model.fit(X_train, y_train)


# =========================================
# 9. Prediction
# =========================================
y_pred = model.predict(X_test)


# =========================================
# 10. Evaluation
# =========================================
print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# =========================================
# 11. Feature Importance
# =========================================
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print("\nFeature Importance:\n", importance)


# =========================================
# 12. Example Prediction
# =========================================
sample = pd.DataFrame({
    'Genre': [1],
    'Director': [10],
    'Actors': [50],
    'Duration': [120],
    'Votes': [5000],
    'MovieAge': [5]
})

predicted_rating = model.predict(sample)
print("\nPredicted Rating for Sample Movie:", predicted_rating[0])