# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

# Load dataset
url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/GlobalTemperatures.csv"
df = pd.read_csv(url)

# -----------------------
# Data Cleaning
# -----------------------
def wrangle(df):
    df = df.copy()

    # Drop unnecessary columns
    df = df.drop(columns=[
        "LandAverageTemperatureUncertainty",
        "LandMaxTemperatureUncertainty",
        "LandMinTemperatureUncertainty",
        "LandAndOceanAverageTemperatureUncertainty"
    ])

    # Convert Celsius to Fahrenheit
    for col in [
        "LandAverageTemperature",
        "LandMaxTemperature",
        "LandMinTemperature",
        "LandAndOceanAverageTemperature"
    ]:
        df[col] = (df[col] * 1.8) + 32

    # Convert date
    df["dt"] = pd.to_datetime(df["dt"])
    df["Year"] = df["dt"].dt.year

    # Filter
    df = df[df["Year"] >= 1850]

    # Drop missing
    df = df.dropna()

    return df

df = wrangle(df)

print(df.head())

# -----------------------
# Heatmap
# -----------------------
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# -----------------------
# Features & Target
# -----------------------
X = df[[
    "LandAverageTemperature",
    "LandMaxTemperature",
    "LandMinTemperature"
]]
y = df["LandAndOceanAverageTemperature"]

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -----------------------
# Baseline Model
# -----------------------
baseline_pred = [y_train.mean()] * len(y_val)
baseline_mse = mean_squared_error(y_val, baseline_pred)
print("Baseline MSE:", round(baseline_mse, 5))

# -----------------------
# Random Forest Model
# -----------------------
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_val)

# Evaluation
mse = mean_squared_error(y_val, y_pred)
print("Random Forest MSE:", round(mse, 5))

# -----------------------
# Plot
# -----------------------
plt.figure(figsize=(8,5))
plt.scatter(y_val, y_pred, alpha=0.5)
plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted")
plt.show()