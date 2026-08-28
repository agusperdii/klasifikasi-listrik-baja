"""Script training model klasifikasi"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "data/Steel_industry_data.csv"
MODELS_DIR = "models"

df = pd.read_csv(DATA_PATH)
print(f"Dataset dimuat: {df.shape[0]:,} baris, {df.shape[1]} kolom")

df_clean = df.copy()
df_clean["date_parsed"] = pd.to_datetime(df_clean["date"], dayfirst=True)
df_clean["Jam"] = (df_clean["NSM"] / 3600).astype(int)
df_clean["Bulan"] = df_clean["date_parsed"].dt.month

df_clean["WeekStatus_enc"] = df_clean["WeekStatus"].map({"Weekday": 0, "Weekend": 1})

target_map = {"Light_Load": 0, "Medium_Load": 1, "Maximum_Load": 2}
df_clean["Load_Type_enc"] = df_clean["Load_Type"].map(target_map)

fitur_numerik = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "Jam",
    "Bulan",
]
scaler_cleaning = StandardScaler()
df_clean[fitur_numerik] = scaler_cleaning.fit_transform(df_clean[fitur_numerik])

df_fe = df_clean.copy()
df_fe["Jam_sin"] = np.sin(2 * np.pi * df_fe["Jam"] / 24)
df_fe["Jam_cos"] = np.cos(2 * np.pi * df_fe["Jam"] / 24)
df_fe["Bulan_sin"] = np.sin(2 * np.pi * df_fe["Bulan"] / 12)
df_fe["Bulan_cos"] = np.cos(2 * np.pi * df_fe["Bulan"] / 12)
df_fe["Total_Reactive_Power"] = (
    df_fe["Lagging_Current_Reactive.Power_kVarh"] + df_fe["Leading_Current_Reactive_Power_kVarh"]
)
df_fe["Power_Ratio"] = df_fe["Usage_kWh"] / (df_fe["Total_Reactive_Power"] + 0.01)
df_fe["PF_Diff"] = df_fe["Lagging_Current_Power_Factor"] - df_fe["Leading_Current_Power_Factor"]
df_fe["Usage_x_LagPF"] = df_fe["Usage_kWh"] * df_fe["Lagging_Current_Power_Factor"]

fitur_baru = [
    "Jam_sin",
    "Jam_cos",
    "Bulan_sin",
    "Bulan_cos",
    "Total_Reactive_Power",
    "Power_Ratio",
    "PF_Diff",
    "Usage_x_LagPF",
]

fitur_awal = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "WeekStatus_enc",
    "Jam",
    "Bulan",
]

scaler_awal = StandardScaler()
X_awal_scaled = pd.DataFrame(
    scaler_awal.fit_transform(df_fe[fitur_awal]), columns=[f"{f}_scaled" for f in fitur_awal]
)
scaler_baru = StandardScaler()
X_baru_scaled = pd.DataFrame(
    scaler_baru.fit_transform(df_fe[fitur_baru]), columns=[f"{f}_scaled" for f in fitur_baru]
)

X_final = pd.concat([X_awal_scaled, X_baru_scaled], axis=1)
y_final = df_fe["Load_Type_enc"]
print(f"Dimensi dataset akhir: {X_final.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_final, test_size=0.2, random_state=42, stratify=y_final
)

models = {
    "k-NN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "Naive Bayes": GaussianNB(),
}

all_models_metrics = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    all_models_metrics[name] = {"accuracy": float(acc), "f1_score_macro": float(f1)}
    print(f"Accuracy {name}: {acc:.4f} | F1-macro: {f1:.4f}")

best_model_name = max(all_models_metrics, key=lambda n: all_models_metrics[n]["accuracy"])
best_model = models[best_model_name]
print(f"\nBest Model: {best_model_name}")

param_grid = {
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"],
}
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42), param_grid=param_grid, cv=5, n_jobs=-1
)
grid_search.fit(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")

y_pred_final = best_model.predict(X_test)
print(classification_report(y_test, y_pred_final, target_names=["Light", "Medium", "Maximum"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_final))

acc_final = all_models_metrics[best_model_name]["accuracy"]
f1_final = all_models_metrics[best_model_name]["f1_score_macro"]

os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(best_model, f"{MODELS_DIR}/model_load_type.pkl")
joblib.dump(models, f"{MODELS_DIR}/all_models.pkl")
joblib.dump(scaler_cleaning, f"{MODELS_DIR}/scaler_cleaning.pkl")
joblib.dump(scaler_awal, f"{MODELS_DIR}/scaler_awal.pkl")
joblib.dump(scaler_baru, f"{MODELS_DIR}/scaler_baru.pkl")
joblib.dump(
    {
        "fitur_numerik": fitur_numerik,
        "fitur_awal": fitur_awal,
        "fitur_baru": fitur_baru,
        "target_map": target_map,
        "target_labels": {v: k for k, v in target_map.items()},
        "best_model_name": best_model_name,
        "accuracy": acc_final,
        "f1_score_macro": f1_final,
        "all_models_metrics": all_models_metrics,
    },
    f"{MODELS_DIR}/model_metadata.pkl",
)

print(
    "Artefak tersimpan di models/: model_load_type.pkl, all_models.pkl, "
    "model_metadata.pkl, scaler_cleaning.pkl, scaler_awal.pkl, scaler_baru.pkl"
)
