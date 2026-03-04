import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -----------------------
# 1. Load Dataset
# -----------------------

df = pd.read_csv("data/youtube_ad_revenue_dataset.csv")

print("Initial Shape:", df.shape)

# -----------------------
# 2. Data Cleaning
# -----------------------

df = df.drop_duplicates()
print("After Removing Duplicates:", df.shape)

# Handle Missing Values
df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------
# 3. Feature Engineering
# -----------------------

df["engagement_rate"] = (df["likes"] + df["comments"]) / df["views"]
df["engagement_rate"].fillna(0, inplace=True)

# -----------------------
# 4. Define Features
# -----------------------

target = "ad_revenue_usd"

numeric_features = [
    "views", "likes", "comments",
    "watch_time_minutes", "video_length_minutes",
    "subscribers", "engagement_rate"
]

categorical_features = ["category", "device", "country"]

X = df[numeric_features + categorical_features]
y = df[target]

# -----------------------
# 5. Preprocessing Pipeline
# -----------------------

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# -----------------------
# 6. Train-Test Split
# -----------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# 7. Try 5 Regression Models
# -----------------------

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor()
}

results = {}

for name, model in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results[name] = (r2, mae, rmse)

    print(f"\n{name}")
    print("R²:", r2)
    print("MAE:", mae)
    print("RMSE:", rmse)

# -----------------------
# 8. Select Best Model
# -----------------------

best_model_name = max(results, key=lambda x: results[x][0])
print("\nBest Model:", best_model_name)

best_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", models[best_model_name])
])

best_model.fit(X_train, y_train)

# Save Model
joblib.dump(best_model, "model/revenue_model.pkl")

print("Model Saved Successfully!")