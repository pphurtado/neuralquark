"""Clasificador de jets de juguete: bosón W frente a QCD.

Requisitos: pip install numpy scikit-learn
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 10_000

# Dos variables por jet: masa (GeV) y subestructura tau21
senal = np.column_stack([rng.normal(80.4, 9, n), rng.normal(0.34, 0.10, n)])
fondo = np.column_stack([12 + rng.exponential(55, n), rng.normal(0.58, 0.14, n)])

X = np.vstack([senal, fondo])
y = np.repeat([1, 0], n)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

modelo = make_pipeline(StandardScaler(), MLPClassifier((16, 16), random_state=0))
modelo.fit(X_train, y_train)

auc = roc_auc_score(y_test, modelo.predict_proba(X_test)[:, 1])
print(f"AUC = {auc:.3f}")
