const API_URL = 'http://127.0.0.1:5000';

// ─── PREDICT ───────────────────────────────────────
async function predict() {
    // Validation
    const age  = document.getElementById('age').value;
    const temp = document.getElementById('temperature').value;
    const dist = document.getElementById('distance_lac_km').value;

    if (!age || !temp || !dist) {
        alert('Please fill all required fields (Remplissez tous les champs obligatoires)');
        return;
    }

    // Collecte des données du formulaire
    const data = {
        age:                    parseInt(age),
        sexe:                   document.getElementById('sexe').value,
        temperature:            parseFloat(temp),
        distance_lac_km:        parseFloat(dist),
        zone_risque:            document.getElementById('zone_risque').value,
        saison_pluies:          document.getElementById('saison_pluies').value,
        fievre:                 document.getElementById('fievre').checked          ? 'Oui' : 'Non',
        maux_tete:              document.getElementById('maux_tete').checked       ? 'Oui' : 'Non',
        frissons:               document.getElementById('frissons').checked        ? 'Oui' : 'Non',
        fatigue:                document.getElementById('fatigue').checked         ? 'Oui' : 'Non',
        nausees:                document.getElementById('nausees').checked         ? 'Oui' : 'Non',
        douleurs_musculaires:   document.getElementById('douleurs_musculaires').checked ? 'Oui' : 'Non',
    };

    // Désactiver le bouton pendant le chargement
    const btn = document.getElementById('btn-predict');
    btn.disabled    = true;
    btn.textContent = '⏳ Calculating... (Calcul en cours...)';

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify(data)
        });

        if (!response.ok) throw new Error('Server error (Erreur serveur)');

        const result = await response.json();
        afficherResultat(result);

    } catch (err) {
        alert(`Connection error (Erreur de connexion) : ${err.message}\nCheck that Flask is running (Vérifiez que Flask est lancé) on http://localhost:5000`);
    } finally {
        btn.disabled    = false;
        btn.textContent = '🔍 Calculate Risk Score (Calculer le Score de Risque)';
    }
}

// ─── AFFICHER RÉSULTAT ─────────────────────────────
function afficherResultat(result) {
    const score   = result.score;
    const couleur = result.couleur;  // vert / jaune / rouge

    // Masquer formulaire, afficher résultats
    document.getElementById('section-form').classList.add('hidden');
    document.getElementById('section-result').classList.remove('hidden');

    // ── Score circle ──────────────────────────────
    const circle = document.getElementById('score-circle');
    circle.className      = `score-circle ${couleur}`;
    document.getElementById('score-value').textContent = `${score}%`;

    // ── Niveau et recommandation ──────────────────
    const niveauEl = document.getElementById('score-niveau');
    const labels   = {
        vert:  '🟢 LOW RISK (Risque Faible)',
        jaune: '🟡 MEDIUM RISK (Risque Moyen)',
        rouge: '🔴 HIGH RISK (Risque Élevé)'
    };
    niveauEl.textContent  = labels[couleur];
    niveauEl.className    = `niveau-${couleur}`;

    document.getElementById('score-recommandation').textContent = result.recommandation;

    // ── Progress bar ──────────────────────────────
    document.getElementById('progress-fill').style.width = `${score}%`;

    // ── SHAP bars ─────────────────────────────────
    const shapContainer = document.getElementById('shap-bars');
    shapContainer.innerHTML = '';

    // Trouver la contribution max pour normaliser les barres
    const maxContrib = Math.max(...result.shap.map(s => Math.abs(s.contribution)));

    result.shap.forEach(item => {
        const pct       = maxContrib > 0 ? (Math.abs(item.contribution) / maxContrib * 100).toFixed(1) : 0;
        const direction = item.contribution >= 0 ? 'positif' : 'negatif';
        const signe     = item.contribution >= 0 ? '▲ Increases risk (Augmente le risque)' : '▼ Decreases risk (Diminue le risque)';
        const label     = formatFeatureName(item.variable);

        shapContainer.innerHTML += `
            <div class="shap-item">
                <div class="shap-label">
                    <span>${label}</span>
                    <span style="color:${direction === 'positif' ? '#e53e3e' : '#38a169'}">${signe}</span>
                </div>
                <div class="shap-bar-bg">
                    <div class="shap-bar-fill ${direction}" style="width: ${pct}%"></div>
                </div>
            </div>
        `;
    });

    // Scroll vers les résultats
    document.getElementById('section-result').scrollIntoView({ behavior: 'smooth' });
}

// ─── FORMAT FEATURE NAME ───────────────────────────
function formatFeatureName(name) {
    const names = {
        temperature:            '🌡️ Temperature (Température)',
        fievre:                 '🔥 Fever (Fièvre)',
        frissons:               '🥶 Chills (Frissons)',
        maux_tete:              '🤕 Headache (Maux de tête)',
        fatigue:                '😴 Fatigue',
        nausees:                '🤢 Nausea (Nausées)',
        douleurs_musculaires:   '💪 Muscle pain (Douleurs musculaires)',
        saison_pluies:          '🌧️ Rainy season (Saison des pluies)',
        distance_lac_km:        '💧 Distance to lake (Distance lac)',
        zone_risque:            '📍 Risk zone (Zone de risque)',
        age:                    '👤 Age (Âge)',
        sexe:                   '⚧️ Gender (Sexe)'
    };
    return names[name] || name;
}

// ─── RESET ─────────────────────────────────────────
function reset() {
    // Réinitialiser le formulaire
    document.getElementById('age').value            = '';
    document.getElementById('temperature').value    = '';
    document.getElementById('distance_lac_km').value = '';
    document.querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = false);

    // Afficher formulaire, masquer résultats
    document.getElementById('section-form').classList.remove('hidden');
    document.getElementById('section-result').classList.add('hidden');

    // Scroll vers le haut
    window.scrollTo({ top: 0, behavior: 'smooth' });
}