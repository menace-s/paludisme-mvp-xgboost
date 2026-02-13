import pickle
import numpy as np
import pandas as pd
import shap
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ─── CHARGEMENT DU MODÈLE ────────────────────────
print("📦 Chargement du modèle...")
with open('modele_paludisme.pkl', 'rb') as f:
    model_data = pickle.load(f)

model     = model_data['model']
scaler    = model_data['scaler']
features  = model_data['features']
explainer = model_data['explainer']
print("✅ Modèle chargé !")

# ─── CONNEXION MONGODB ───────────────────────────
try:
    client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=2000)
    client.server_info()
    db               = client['paludisme_db']
    col_predictions  = db['predictions']
    col_patients     = db['patients']
    MONGO_OK = True
    print("✅ MongoDB connecté !")
except Exception:
    MONGO_OK = False
    print("⚠️  MongoDB non disponible - mode sans base de données")

# ─── HELPERS ─────────────────────────────────────
def get_niveau_risque(score):
    if score >= 70:
        return {"niveau": "ÉLEVÉ",  "couleur": "rouge",  "code": 3}
    elif score >= 30:
        return {"niveau": "MOYEN",  "couleur": "jaune",  "code": 2}
    else:
        return {"niveau": "FAIBLE", "couleur": "vert",   "code": 1}

def get_recommandation(score):
    if score >= 70:
        return ("Réaliser immédiatement un test de dépistage (TDR). "
                "Orienter vers un médecin en urgence. "
                "Envisager une hospitalisation si signes de gravité.")
    elif score >= 30:
        return ("Effectuer un test de diagnostic rapide (TDR). "
                "Réévaluer selon le résultat. "
                "Surveiller l'évolution des symptômes.")
    else:
        return ("Risque faible détecté. "
                "Donner des conseils de prévention (moustiquaire, répulsifs). "
                "Recontacter si aggravation des symptômes.")

def convertir_patient(data):
    """Convertit les données du formulaire en format numérique"""
    return {
        'age':                  float(data.get('age', 0)),
        'sexe':                 1 if data.get('sexe') == 'M' else 0,
        'temperature':          float(data.get('temperature', 37.0)),
        'fievre':               1 if data.get('fievre') == 'Oui' else 0,
        'maux_tete':            1 if data.get('maux_tete') == 'Oui' else 0,
        'frissons':             1 if data.get('frissons') == 'Oui' else 0,
        'fatigue':              1 if data.get('fatigue') == 'Oui' else 0,
        'nausees':              1 if data.get('nausees') == 'Oui' else 0,
        'douleurs_musculaires': 1 if data.get('douleurs_musculaires') == 'Oui' else 0,
        'saison_pluies':        1 if data.get('saison_pluies') == 'Oui' else 0,
        'distance_lac_km':      float(data.get('distance_lac_km', 10.0)),
        'zone_risque':          {'Elevee': 2, 'Moyenne': 1, 'Faible': 0}.get(
                                    data.get('zone_risque', 'Faible'), 0)
    }

# ─── ROUTES ──────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':  'ok',
        'modele':  'XGBoost',
        'mongo':   MONGO_OK,
        'version': '1.0.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'erreur': 'Données manquantes'}), 400

        # Conversion et préparation
        patient      = convertir_patient(data)
        patient_df   = pd.DataFrame([patient])[features]
        patient_sc   = scaler.transform(patient_df)

        # Prédiction
        score        = float(model.predict_proba(patient_sc)[0][1] * 100)
        niveau       = get_niveau_risque(score)
        recommandation = get_recommandation(score)

        # Valeurs SHAP pour explication locale
        shap_vals    = explainer(patient_sc)
        shap_list    = [
            {
                'variable':    features[i],
                'valeur':      float(patient_df.iloc[0, i]),
                'contribution': float(shap_vals.values[0][i])
            }
            for i in range(len(features))
        ]
        # Trier par contribution absolue décroissante
        shap_list.sort(key=lambda x: abs(x['contribution']), reverse=True)

        # Construction de la réponse
        result = {
            'score':          round(score, 2),
            'niveau':         niveau['niveau'],
            'couleur':        niveau['couleur'],
            'recommandation': recommandation,
            'shap':           shap_list[:5],  # Top 5 facteurs
            'timestamp':      datetime.now().isoformat()
        }

        # Sauvegarde MongoDB si disponible
        if MONGO_OK:
            doc = {**result, 'donnees_patient': data}
            col_predictions.insert_one(doc)

        return jsonify(result)

    except Exception as e:
        return jsonify({'erreur': str(e)}), 500


@app.route('/historique', methods=['GET'])
def historique():
    """Retourne les 10 dernières prédictions"""
    if not MONGO_OK:
        return jsonify({'erreur': 'MongoDB non disponible'}), 503
    try:
        docs = list(col_predictions.find(
            {}, {'_id': 0}
        ).sort('timestamp', -1).limit(10))
        return jsonify(docs)
    except Exception as e:
        return jsonify({'erreur': str(e)}), 500


if __name__ == '__main__':
    print("\n🚀 Serveur démarré sur http://localhost:5000")
    app.run(debug=True, port=5000)