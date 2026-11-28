"""
Disease Prediction — Flask Backend
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, jsonify, request, send_from_directory
import pandas as pd
import numpy as np
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

app = Flask(__name__, static_folder='static', template_folder='static')

# ─── GLOBALS ─────────────────────────────────────────────────
feature_cols = []
le           = None
results      = {}
is_ready     = False

# ─── TRAIN ON STARTUP ────────────────────────────────────────
def train_models():
    global feature_cols, le, results, is_ready

    base = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base, "Training.csv")
    test_path  = os.path.join(base, "Testing.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("⚠  Training.csv / Testing.csv not found next to app.py")
        print("   Place both CSV files in the same folder and restart.")
        return

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)

    for df in [df_train, df_test]:
        df.columns = df.columns.str.strip()
        df['prognosis'] = df['prognosis'].str.strip()

    df_train = df_train.drop(columns=[c for c in df_train.columns if 'Unnamed' in c])
    df_test  = df_test.drop(columns=[c for c in df_test.columns  if 'Unnamed' in c])

    feature_cols = [c for c in df_train.columns if c != 'prognosis']

    X_train = df_train[feature_cols].values
    X_test  = df_test[feature_cols].values

    le = LabelEncoder()
    y_train = le.fit_transform(df_train['prognosis'].values)
    y_test  = le.transform(df_test['prognosis'].values)

    models = {
        "Decision Tree"       : DecisionTreeClassifier(random_state=42),
        "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Naive Bayes"         : GaussianNB(),
        "SVM"                 : SVC(kernel='rbf', C=10, probability=True, random_state=42),
        "KNN"                 : KNeighborsClassifier(n_neighbors=1),
        "Logistic Regression" : LogisticRegression(max_iter=2000, random_state=42),
    }

    print("\n🔬 Training models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = {"model": model, "accuracy": round(acc * 100, 2)}
        print(f"   {name:<26} {acc:.2%}")

    is_ready = True
    best = max(results, key=lambda n: results[n]["accuracy"])
    print(f"\n✅ Ready! Best model: {best} ({results[best]['accuracy']}%)")


# ─── ROUTES ──────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/status')
def status():
    best = max(results, key=lambda n: results[n]["accuracy"]) if results else None
    return jsonify({
        "ready"       : is_ready,
        "symptom_count": len(feature_cols),
        "disease_count": len(le.classes_) if le else 0,
        "model_count"  : len(results),
        "best_model"   : best,
        "best_accuracy": results[best]["accuracy"] if best else 0,
    })

@app.route('/api/symptoms')
def get_symptoms():
    return jsonify({"symptoms": feature_cols})

@app.route('/api/diseases')
def get_diseases():
    return jsonify({"diseases": list(le.classes_) if le else []})

@app.route('/api/model_accuracies')
def model_accuracies():
    return jsonify({
        name: res["accuracy"] for name, res in results.items()
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if not is_ready:
        return jsonify({"error": "Models not trained yet"}), 503

    data     = request.json
    symptoms = data.get("symptoms", [])

    if not symptoms:
        return jsonify({"error": "No symptoms provided"}), 400

    # Build input vector
    vec = np.zeros(len(feature_cols))
    recognised   = []
    unrecognised = []
    for s in symptoms:
        s_clean = s.strip().lower().replace(' ', '_')
        if s_clean in feature_cols:
            vec[feature_cols.index(s_clean)] = 1
            recognised.append(s_clean)
        else:
            unrecognised.append(s)

    # Ensemble: average probabilities across all models
    vote_scores = np.zeros(len(le.classes_))
    individual  = {}

    for name, res in results.items():
        m    = res["model"]
        pred = m.predict(vec.reshape(1, -1))[0]
        disease_name = le.inverse_transform([pred])[0]
        conf = 0.0
        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(vec.reshape(1, -1))[0]
            vote_scores += proba
            conf = round(float(proba[pred]) * 100, 1)
        else:
            vote_scores[pred] += 1
            conf = 100.0
        individual[name] = {"disease": disease_name, "confidence": conf, "accuracy": res["accuracy"]}

    vote_scores /= len(results)
    top_idx = np.argsort(vote_scores)[::-1][:5]

    ensemble = []
    for i in top_idx:
        score = float(vote_scores[i])
        if score > 0:
            ensemble.append({
                "disease"   : le.inverse_transform([i])[0],
                "confidence": round(score * 100, 1)
            })

    return jsonify({
        "ensemble"    : ensemble,
        "individual"  : individual,
        "recognised"  : recognised,
        "unrecognised": unrecognised,
    })

@app.route('/api/feature_importance')
def feature_importance():
    if "Random Forest" not in results:
        return jsonify({"error": "Model not ready"}), 503
    rf = results["Random Forest"]["model"]
    imp = pd.Series(rf.feature_importances_, index=feature_cols)
    top = imp.sort_values(ascending=False).head(15)
    return jsonify({
        "symptoms"    : [s.replace('_', ' ').title() for s in top.index.tolist()],
        "importances" : [round(float(v), 4) for v in top.values],
    })


# ─── MAIN ────────────────────────────────────────────────────
if __name__ == '__main__':
    train_models()
    print("\n🌐 Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000)
