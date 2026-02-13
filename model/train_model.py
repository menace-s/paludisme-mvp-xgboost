import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib
matplotlib.use('Agg')  # Mode sans fenêtre graphique
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

print("🚀 Entraînement XGBoost + SHAP")
print("=" * 50)

# ─── 1. CHARGEMENT ───────────────────────────────
print("\n📂 Chargement des données...")
try:
    df = pd.read_csv('../data/donnees_paludisme.csv')
    print(f"   ✅ {len(df)} patients chargés")
except FileNotFoundError:
    print("   ❌ Fichier introuvable ! Lancez d'abord generate_data.py")
    exit()

# ─── 2. PRÉTRAITEMENT ────────────────────────────
print("\n🔧 Prétraitement...")

# Conversion des variables catégorielles
mappings = {
    'fievre':               {'Oui': 1, 'Non': 0},
    'maux_tete':            {'Oui': 1, 'Non': 0},
    'frissons':             {'Oui': 1, 'Non': 0},
    'fatigue':              {'Oui': 1, 'Non': 0},
    'nausees':              {'Oui': 1, 'Non': 0},
    'douleurs_musculaires': {'Oui': 1, 'Non': 0},
    'saison_pluies':        {'Oui': 1, 'Non': 0},
    'sexe':                 {'M': 1,   'F': 0},
    'zone_risque':          {'Elevee': 2, 'Moyenne': 1, 'Faible': 0},
    'resultat_test':        {'Positif': 1, 'Negatif': 0}
}

for col, mapping in mappings.items():
    df[col] = df[col].map(mapping)

print("   ✅ Variables converties")

# Features et target
features = ['age', 'sexe', 'temperature', 'fievre', 'maux_tete',
            'frissons', 'fatigue', 'nausees', 'douleurs_musculaires',
            'saison_pluies', 'distance_lac_km', 'zone_risque']

X = df[features]
y = df['resultat_test']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   ✅ Données normalisées")

# ─── 3. SPLIT TRAIN / TEST ───────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✂️  Train (Entraînement) : {len(X_train)} | Test : {len(X_test)}")

# ─── 4. ENTRAÎNEMENT XGBOOST ─────────────────────
print("\n🤖 Training XGBoost model (Entraînement du modèle)...")

model = XGBClassifier(
    n_estimators=100,       # Nombre d'arbres
    max_depth=4,            # Profondeur max de chaque arbre
    learning_rate=0.1,      # Taux d'apprentissage
    subsample=0.8,          # % de données par arbre
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)
print("   ✅ XGBoost model trained (Modèle entraîné) !")

# ─── 5. ÉVALUATION ───────────────────────────────
print("\n📊 Model evaluation (Évaluation des performances)...")

y_pred       = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc      = roc_auc_score(y_test, y_pred_proba)

print(f"   📈 Accuracy (Précision globale)  : {accuracy * 100:.2f}%")
print(f"   📈 AUC-ROC (Aire sous la courbe) : {auc:.4f}")
print("\n📋 Classification report (Rapport de classification) :")
print(classification_report(y_test, y_pred,
      target_names=['Negative (Négatif)', 'Positive (Positif)'], zero_division=0))

cm = confusion_matrix(y_test, y_pred)
print("🎯 Confusion matrix (Matrice de confusion) :")
print(f"   True Negatives  (Vrais Négatifs) : {cm[0][0]} | False Positives (Faux Positifs) : {cm[0][1]}")
print(f"   False Negatives (Faux Négatifs)  : {cm[1][0]} | True Positives  (Vrais Positifs): {cm[1][1]}")

# ─── 6. SHAP ─────────────────────────────────────
print("\n🔍 Computing SHAP values (Calcul des valeurs SHAP)...")

explainer   = shap.Explainer(model)
shap_values = explainer(X_train)

# Graphique d'importance globale
plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values,
    X_train,
    feature_names=features,
    show=False
)
plt.title("Importance des variables - SHAP")
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ SHAP plot saved (Graphique sauvegardé) : shap_summary.png")

# ─── 7. SAUVEGARDE ───────────────────────────────
print("\n💾 Saving model (Sauvegarde du modèle)...")

model_data = {
    'model':      model,
    'scaler':     scaler,
    'features':   features,
    'explainer':  explainer,
    'accuracy':   accuracy,
    'auc':        auc
}

with open('modele_paludisme.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("   ✅ Model saved (Modèle sauvegardé) : modele_paludisme.pkl")

# ─── 8. TEST RAPIDE ──────────────────────────────
print("\n🧪 Quick test (Test rapide) with a sample patient (patient fictif)...")

patient_test = pd.DataFrame([{
    'age': 35, 'sexe': 1, 'temperature': 39.2,
    'fievre': 1, 'maux_tete': 1, 'frissons': 1,
    'fatigue': 1, 'nausees': 0, 'douleurs_musculaires': 1,
    'saison_pluies': 1, 'distance_lac_km': 2.5, 'zone_risque': 2
}])

patient_scaled = scaler.transform(patient_test)
score          = model.predict_proba(patient_scaled)[0][1] * 100

niveau = "🔴 HIGH (Élevé)"   if score >= 70 else \
         "🟡 MEDIUM (Moyen)" if score >= 30 else \
         "🟢 LOW (Faible)"

print(f"   Risk score (Score de risque) : {score:.1f}% → {niveau}")

print("\n" + "=" * 50)
print("✅ TRAINING COMPLETED SUCCESSFULLY (Entraînement terminé avec succès) !")
print("   Move (Déplacez) 'modele_paludisme.pkl' to (dans) backend/")
print("=" * 50)