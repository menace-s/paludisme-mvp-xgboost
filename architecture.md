# 🎓 Explication du Fonctionnement Complet

---

## 🏗️ **Vue d'ensemble : Les 3 parties qui travaillent ensemble**

```
[FRONTEND]          [BACKEND]           [MODÈLE IA]
index.html    →     app.py        →     modele_paludisme.pkl
style.css           Flask               XGBoost + SHAP
script.js           API REST
```

Imaginez un **restaurant** :
- **Frontend** = Le client qui commande (interface)
- **Backend Flask** = Le serveur qui prend la commande (API)
- **Modèle XGBoost** = Le cuisinier qui prépare le plat (calcul du score)

---

## 1️⃣ **Le Frontend : Ce que voit l'utilisateur**

### **index.html**
C'est simplement la **structure visuelle** de la page :
- Les champs du formulaire (âge, température, symptômes...)
- La zone d'affichage du résultat
- Les boutons

### **style.css**
C'est la **mise en forme** (couleurs, tailles, disposition). Rien de logique ici.

### **script.js**
C'est **le cerveau du frontend**. Quand l'utilisateur clique sur le bouton, voici ce qui se passe :

```
Étape 1 : L'utilisateur remplit le formulaire
            age = 35
            temperature = 39.2
            fievre = coché (Oui)
            ...

Étape 2 : Il clique sur "Calculate Risk Score"

Étape 3 : JavaScript collecte toutes les valeurs
            data = {
                age: 35,
                temperature: 39.2,
                fievre: "Oui",
                ...
            }

Étape 4 : JavaScript ENVOIE ces données à Flask
            → fetch("http://localhost:5000/predict", data)

Étape 5 : Flask répond avec le score
            ← { score: 85.3, couleur: "rouge", ... }

Étape 6 : JavaScript affiche le résultat
            → Cercle rouge avec 85.3%
            → Recommandations
            → Graphique SHAP
```

---

## 2️⃣ **Flask : Le pont entre Frontend et Modèle IA**

### **Comment Flask fonctionne ?**

Flask est un **serveur web** écrit en Python. Il "écoute" les requêtes qui arrivent sur `http://localhost:5000`.

```
Flask écoute en permanence...

"Oh ! Une requête arrive sur /predict !"
   → Je la reçois
   → Je la traite
   → Je réponds
```

### **Les routes Flask (comme des adresses postales)**

```python
@app.route('/predict', methods=['POST'])
def predict():
    ...
```

Cela veut dire :
- **`/predict`** = l'adresse que le frontend appelle
- **`POST`** = le frontend envoie des données (pas juste consulter)
- **`def predict()`** = la fonction qui s'exécute quand cette adresse est appelée

---

## 3️⃣ **La Conversation Flask ↔ Modèle IA**

### **C'est LA partie la plus importante. Voici exactement ce qui se passe :**

```
FRONTEND                    FLASK                      MODÈLE
   |                          |                           |
   |-- Envoie JSON ---------->|                           |
   |   {age:35,               |                           |
   |    temperature:39.2,     |                           |
   |    fievre:"Oui"...}      |                           |
                              |                           |
                              |-- 1. Reçoit les données   |
                              |                           |
                              |-- 2. Convertit            |
                              |   "Oui" → 1              |
                              |   "Non" → 0              |
                              |                           |
                              |-- 3. Normalise            |
                              |   scaler.transform()      |
                              |                           |
                              |-- 4. Demande au modèle -->|
                              |   predict_proba()         |
                              |                           |
                              |<-- 5. Reçoit le score ----|
                              |   [0.147, 0.853]          |
                              |   (14.7% négatif,         |
                              |    85.3% positif)         |
                              |                           |
                              |-- 6. Demande SHAP ------->|
                              |   explainer(données)      |
                              |                           |
                              |<-- 7. Reçoit explications-|
                              |   [fievre:+0.35,          |
                              |    temperature:+0.28...]   |
                              |                           |
                              |-- 8. Construit réponse    |
                              |   score = 85.3%           |
                              |   couleur = "rouge"       |
                              |   recommandation = "..."  |
                              |                           |
   |<-- Renvoie JSON ---------|                           |
   |   {score:85.3,           |                           |
   |    couleur:"rouge"...}   |                           |
```

---

## 4️⃣ **Zoom sur chaque étape dans app.py**

### **Étape 1 : Flask reçoit les données**
```python
data = request.get_json()
# data = {"age": 35, "temperature": 39.2, "fievre": "Oui", ...}
```
Flask reçoit le JSON envoyé par JavaScript et le transforme en dictionnaire Python.

---

### **Étape 2 : Conversion des données**
```python
patient = convertir_patient(data)
# "Oui" → 1 | "Non" → 0 | "Elevee" → 2...
```
Le modèle ne comprend que les **chiffres** ! On convertit donc tout en nombres.

```
AVANT conversion         APRÈS conversion
─────────────────────────────────────────
fievre = "Oui"    →      fievre = 1
frissons = "Non"  →      frissons = 0
zone = "Elevee"   →      zone = 2
sexe = "M"        →      sexe = 1
```

---

### **Étape 3 : Normalisation (scaler)**
```python
patient_sc = scaler.transform(patient_df)
```

Le scaler a été **entraîné avec les données d'origine**. Il se souvient des valeurs min/max et remet tout sur la même échelle.

```
AVANT normalisation      APRÈS normalisation
──────────────────────────────────────────────
age = 35          →      age = 0.23
temperature = 39.2 →     temperature = 1.85
distance = 2.5    →      distance = -0.87
fievre = 1        →      fievre = 0.65
```

**Pourquoi est-ce important ?**
Si on ne normalise pas, XGBoost pourrait croire que `temperature = 39` est 39 fois plus important que `fievre = 1`. La normalisation évite ça.

---

### **Étape 4 : XGBoost calcule le score**
```python
score = float(model.predict_proba(patient_sc)[0][1] * 100)
```

`predict_proba` retourne **deux probabilités** :
```
[0.147,  0.853]
  ↑        ↑
Proba     Proba
Négatif   Positif
(pas     (a le
 malade)  paludisme)
```

On prend la **deuxième valeur** `[1]` = probabilité d'avoir le paludisme = **85.3%**

---

### **Étape 5 : SHAP explique la décision**
```python
shap_vals = explainer(patient_sc)
```

SHAP analyse la prédiction et dit :
```
"Le score de 85.3% s'explique ainsi :"

fievre          : +0.35  → Augmente le risque de 35%
temperature     : +0.28  → Augmente le risque de 28%
saison_pluies   : +0.18  → Augmente le risque de 18%
distance_lac    : +0.15  → Augmente le risque de 15%
fatigue         : +0.09  → Augmente le risque de 9%
```

Ces valeurs sont affichées sous forme de **barres de progression** dans l'interface.

---

### **Étape 6 : Construction et envoi de la réponse**
```python
result = {
    'score':          85.3,
    'niveau':         'ÉLEVÉ',
    'couleur':        'rouge',
    'recommandation': 'Réaliser immédiatement un TDR...',
    'shap':           [...],
    'timestamp':      '2025-02-13T10:30:00'
}
return jsonify(result)
```

Flask transforme ce dictionnaire Python en **JSON** et le renvoie au frontend.

---

## 5️⃣ **Le modèle .pkl : C'est quoi exactement ?**

```python
# Dans train_model.py on sauvegarde :
model_data = {
    'model':     model,      # XGBoost entraîné (les règles apprises)
    'scaler':    scaler,     # Les paramètres de normalisation
    'features':  features,   # Liste des colonnes dans le bon ordre
    'explainer': explainer   # L'outil SHAP
}
pickle.dump(model_data, f)
```

Le fichier `.pkl` est comme une **"boîte magique congelée"** qui contient :
- XGBoost avec tous les arbres de décision appris
- Le scaler avec les min/max mémorisés
- L'explainer SHAP prêt à expliquer les prédictions

Quand Flask démarre, il **décharge cette boîte** en mémoire :
```python
with open('modele_paludisme.pkl', 'rb') as f:
    model_data = pickle.load(f)
```

Et garde tout en mémoire pour répondre rapidement à chaque requête.

---

## 🔄 **Résumé en une image**

```
┌─────────────────────────────────────────────────────┐
│                    CYCLE COMPLET                    │
│                                                     │
│  1. Utilisateur saisit les symptômes               │
│             ↓                                       │
│  2. JavaScript collecte et envoie à Flask (JSON)   │
│             ↓                                       │
│  3. Flask convertit "Oui/Non" → 0/1               │
│             ↓                                       │
│  4. Flask normalise avec le scaler                 │
│             ↓                                       │
│  5. XGBoost calcule → [14.7%, 85.3%]              │
│             ↓                                       │
│  6. SHAP explique → quels facteurs contribuent     │
│             ↓                                       │
│  7. Flask construit la réponse JSON                │
│             ↓                                       │
│  8. JavaScript affiche le score + explications     │
│                                                     │
│  ⏱️ Tout ça en moins de 1 seconde !               │
└─────────────────────────────────────────────────────┘
```

---

**Vous avez des questions sur une étape spécifique ?**
**Ou on teste l'application complète maintenant ?** 🚀