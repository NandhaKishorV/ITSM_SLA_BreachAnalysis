import pandas as pd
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
model = make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                      LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(X[old], y[old])

print("Learned from:", old.sum(), "Tested on:", (~old).sum())
print(classification_report(y[~old], model.predict(X[~old]), target_names=["on time", "late"]))
print("ROC-AUC:", round(roc_auc_score(y[~old], model.predict_proba(X[~old])[:, 1]), 3))
