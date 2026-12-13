import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# -----------------------------
# Load datasets
# -----------------------------
df_encoded = pd.read_csv("../../data/Cleaned_final_Dataset.csv")
df_decoded = pd.read_csv("../../data/Dataset_country.csv")

df=pd.read_csv("../../data/Cleaned_final_Dataset.csv")


# Build mapping dictionary
encoded_ids = df_encoded["country"].unique()
country_names = df_decoded["Country"].unique()
id_to_country = dict(zip(encoded_ids, country_names))
country_to_id = {v: k for k, v in id_to_country.items()}

# -----------------------------
# Feature Engineering
# -----------------------------
df_encoded["exports_to_imports_ratio"] = df_encoded["exports_in_billions"] / df_encoded["imports_in_billions"]
df_encoded["gcf_per_capita"] = df_encoded["gcf_in_billions"] / df_encoded["population_in_millions"]
df_encoded["imports_per_capita"] = df_encoded["imports_in_billions"] / df_encoded["population_in_millions"]
df_encoded["exports_per_capita"] = df_encoded["exports_in_billions"] / df_encoded["population_in_millions"]
df_encoded["trade_balance"] = df_encoded["exports_in_billions"] - df_encoded["imports_in_billions"]
df_encoded["fdi_to_gcf_ratio"] = df_encoded["foreign_direct_investment"] / df_encoded["gcf_in_billions"]

df_encoded = df_encoded.dropna()

# -----------------------------
# Modeling with XGBoost
# -----------------------------
drop_features = [
    "fdi_growth", "imports_growth", "exports_growth", "gcf_growth",
    "lagged_gdp_growth", "lagged_fdi", "lagged_exports"
]

X = df_encoded.drop(columns=["gdp_growth_rate"] + [f for f in drop_features if f in df_encoded.columns])
y = df_encoded["gdp_growth_rate"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42
)
model.fit(X_train, y_train)

# -----------------------------
# Prediction Function
# -----------------------------
def predict(country_name, year, fdi, imports, exports, population, gcf):
    if country_name not in country_to_id:
        raise ValueError(f"Country '{country_name}' not found in mapping.")
    
    encoded_id = country_to_id[country_name]
    
    input_data = pd.DataFrame({
        "country": [encoded_id],
        "year": [year],
        "foreign_direct_investment": [fdi],
        "imports_in_billions": [imports],
        "exports_in_billions": [exports],
        "population_in_millions": [population],
        "gcf_in_billions": [gcf]
    })
    
    # Apply same feature engineering
    input_data["exports_to_imports_ratio"] = input_data["exports_in_billions"] / input_data["imports_in_billions"]
    input_data["gcf_per_capita"] = input_data["gcf_in_billions"] / input_data["population_in_millions"]
    input_data["imports_per_capita"] = input_data["imports_in_billions"] / input_data["population_in_millions"]
    input_data["exports_per_capita"] = input_data["exports_in_billions"] / input_data["population_in_millions"]
    input_data["trade_balance"] = input_data["exports_in_billions"] - input_data["imports_in_billions"]
    input_data["fdi_to_gcf_ratio"] = input_data["foreign_direct_investment"] / input_data["gcf_in_billions"]
    
    prediction = model.predict(input_data)
    return print(prediction[0], {country_name})





# -----------------------------
# Save model and mappings
# -----------------------------
model_artifacts = {
    "model": model,
    "country_to_id": country_to_id,
    "id_to_country": id_to_country,
}
with open("gdp_growth_model2.pkl", "wb") as f:
     pickle.dump(model_artifacts, f)
     
print("Model saved successfully as gdp_growth_model.pkl")
