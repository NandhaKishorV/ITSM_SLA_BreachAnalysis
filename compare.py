import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("incident_event_log.csv", na_values="?", low_memory=False)
df["opened_at"] = pd.to_datetime(df["opened_at"], dayfirst=True)
df = df.sort_values(["number", "sys_mod_count"])

# first row = what we knew at the start; last row = how it ended
first = df.groupby("number").head(1).set_index("number")
last = df.groupby("number").tail(1).set_index("number")
first["breached"] = (~last["made_sla"].astype(bool)).astype(int)

features = ["contact_type", "location", "category", "subcategory",
            "impact", "urgency", "priority", "assignment_group"]
X = first[features].fillna("unknown").astype(str)
y = first["breached"]

# learn from older tickets, test on newer ones
old = first["opened_at"] < "2016-05-01"
models = {
    "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            class_weight="balanced", random_state=42),
}

for name, clf in models.items():
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), clf)
    model.fit(X[old], y[old])
    risk = pd.Series(model.predict_proba(X[~old])[:, 1], index=y[~old].index)

    # check only the riskiest 10% of new tickets: how many are really late?
    top = risk.sort_values(ascending=False).head(int(len(risk) * 0.10)).index
    print(name)
    print("  ROC-AUC:", round(roc_auc_score(y[~old], risk), 3))
    print("  Late among riskiest 10%:", round(100 * y.loc[top].mean(), 1), "%")
    print("  Share of all late tickets caught:", round(100 * y.loc[top].sum() / y[~old].sum(), 1), "%")
