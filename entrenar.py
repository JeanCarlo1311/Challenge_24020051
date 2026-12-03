# ==============================================================================
# entrenar.py - Entrenamiento del modelo de Mantenimiento Predictivo
# ==============================================================================
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("📂 1. Cargando 'sensores_planta.csv'...")
try:
    df = pd.read_csv("sensores_planta.csv")
except FileNotFoundError:
    print("❌ No se encontró 'sensores_planta.csv' en esta carpeta.")
    raise SystemExit(1)

df.columns = df.columns.str.strip().str.lower()
df = df.dropna()
print(f"✅ Registros válidos: {len(df)}")

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
X = df[FEATURES]
y = df["estado"].astype(int)

# stratify=y asegura que los 3 estados aparezcan en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("🧠 2. Entrenando RandomForestClassifier...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

if precision < 0.80:
    print("⚠️ La precisión es menor a 80%. Revisa o amplía tu dataset.")

joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("✅ 3. Modelo exportado como 'modelo_mantenimiento.pkl'")