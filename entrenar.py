import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Cargar y limpiar datos
df = pd.read_csv("sensores_planta.csv").dropna()

features = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
X = df[features]
y = df["estado"].astype(int)

# 2. División 80% entrenamiento / 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Entrenar RandomForestClassifier
modelo = RandomForestClassifier(n_estimators=150, random_state=42)
modelo.fit(X_train, y_train)

# 4. Evaluar precisión en consola
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"Total de registros limpios: {len(df)}")
print(f"Precisión del modelo (Accuracy): {precision * 100:.2f}%")

# 5. Exportar modelo
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("Modelo exportado correctamente en 'modelo_mantenimiento.pkl'.")