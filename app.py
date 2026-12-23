import os

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["contact_type", "location", "category", "subcategory",
            "impact", "urgency", "priority", "assignment_group"]

DATA_FILE = ("incident_data.csv.gz" if os.path.exists("incident_data.csv.gz")
             else "incident_event_log.csv")
STAGES = ["New", "Active", "Awaiting User Info", "Awaiting Vendor", "Awaiting Problem"]

st.set_page_config(page_title="ITSM Incident Intelligence", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE, na_values="?", low_memory=False)
    df["opened_at"] = pd.to_datetime(df["opened_at"], dayfirst=True)
    df = df.sort_values(["number", "sys_mod_count"])
    first = df.groupby("number").head(1).set_index("number")
    last = df.groupby("number").tail(1).set_index("number")
    first["breached"] = (~last["made_sla"].astype(bool)).astype(int)
    last["breached"] = first["breached"]
    first[FEATURES] = first[FEATURES].fillna("unknown").astype(str)

    # hours each ticket spent in each stage (time until its next update)
    df["sys_updated_at"] = pd.to_datetime(df["sys_updated_at"], dayfirst=True)
    df["hours"] = (df.groupby("number")["sys_updated_at"].shift(-1)
                   - df["sys_updated_at"]).dt.total_seconds() / 3600
    stages = (df.groupby(["number", "incident_state"])["hours"].sum()
              .unstack(fill_value=0)[STAGES])
    last["teams_touched"] = df.groupby("number")["assignment_group"].nunique()
    last["priority_changed"] = first["priority"] != last["priority"].astype(str)
    return first, last, stages


@st.cache_resource
def train_model():
    first, _, _ = load_data()
    old = first["opened_at"] < "2016-05-01"
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(first.loc[old, FEATURES], first.loc[old, "breached"])
    newer_scores = model.predict_proba(first.loc[~old, FEATURES])[:, 1]
    return model, newer_scores


first, last, stages = load_data()
model, newer_scores = train_model()

@st.cache_data
def tag_root_causes():
    """Main factor for every late ticket (a Pareto-style root-cause tag).

    1. A stage counts as a factor if the ticket spent 24+ hours there and at
       least 3x what a typical on-time ticket spends there.
    2. The main factor is the stage with the most extra hours.
    3. If no stage qualifies: reassigned 2+ times, then reopened.
    4. Otherwise: no clear factor.
    """
    late = last["breached"] == 1
    typical = stages[~late].mean()
    hours = stages[late]
    flagged = (hours >= 24) & (hours >= 3 * typical)
    extra = (hours - typical).clip(lower=0).where(flagged, 0)
    worst = extra.idxmax(axis=1)
    tags = {}
    for number in hours.index:
        if extra.loc[number].max() > 0:
            tags[number] = "Too long in " + worst[number]
        elif last.loc[number, "reassignment_count"] >= 2:
            tags[number] = "Reassigned 2+ times"
        elif last.loc[number, "reopen_count"] > 0:
            tags[number] = "Reopened"
        else:
            tags[number] = "No clear factor"
    return pd.Series(tags)


st.title("ITSM Incident Intelligence")
st.caption("Public ServiceNow incident log from the UCI repository (CC BY 4.0)")

a, b, c = st.columns(3)
a.metric("Incidents", f"{len(last):,}")
b.metric("Breached SLA", f"{last['breached'].mean():.1%}")
c.metric("Passed to someone else at least once",
         f"{(last['reassignment_count'] > 0).mean():.1%}")

left, right = st.columns(2)
with left:
    st.subheader("Breach rate (%) by priority")
    st.bar_chart(last.groupby("priority")["breached"].mean() * 100)
with right:
    st.subheader("Breach rate (%) by times reassigned")
    passed = last["reassignment_count"].clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3 or more"})
    st.bar_chart(last.groupby(passed)["breached"].mean() * 100)

st.subheader("Teams with the highest breach rate (100+ incidents)")
teams = last.groupby("assignment_group")["breached"].agg(["count", "mean"])
teams = teams[teams["count"] >= 100].sort_values("mean", ascending=False).head(10)
teams["mean"] = (teams["mean"] * 100).round(1)
st.dataframe(teams.rename(columns={"count": "Incidents", "mean": "Breach rate (%)"}))

st.header("Where late tickets lose time")
avg = pd.DataFrame({
    "On time": stages[last["breached"] == 0].mean(),
    "Late": stages[last["breached"] == 1].mean(),
})
st.bar_chart(avg)
st.caption("Average hours per ticket in each stage. Late tickets are late by "
           "definition, so this shows where the extra time sits, not what caused it.")

st.header("Main factor behind late tickets")
tags = tag_root_causes()
counts = tags.value_counts()
st.bar_chart(counts)
share = (counts / counts.sum() * 100).round(1)
st.dataframe(pd.DataFrame({"Late tickets": counts, "Share (%)": share}))
st.caption("Each late ticket gets one main factor: the stage where it lost the most "
           "extra time compared with a typical on-time ticket. These are factors "
           "that go with lateness, not proven causes.")

st.header("Handoffs between teams")
touched = last[last["teams_touched"] > 0]
labels = touched["teams_touched"].clip(upper=4).map(
    {1: "1 team", 2: "2 teams", 3: "3 teams", 4: "4+ teams"})
hand = touched.groupby(labels)["breached"].agg(["count", "mean"])
hand["mean"] = (hand["mean"] * 100).round(1)
st.bar_chart(hand["mean"])
st.dataframe(hand.rename(columns={"count": "Tickets", "mean": "Late (%)"}))
st.caption("The more teams a ticket passes through, the more often it is late. "
           "A common fix is an agreement between teams (an OLA) on how fast "
           "the receiving team must respond.")

st.header("Priority changed after opening")
chg = last.groupby("priority_changed")["breached"].agg(["count", "mean"])
chg["mean"] = (chg["mean"] * 100).round(1)
chg.index = chg.index.map({False: "Priority unchanged", True: "Priority changed"})
st.dataframe(chg.rename(columns={"count": "Tickets", "mean": "Late (%)"}))
st.caption("Few tickets change priority, but most of those are late. Many were "
           "raised to a higher priority, which has a tighter deadline, so the "
           "deadline itself may have become stricter.")

st.header("What to check next")
ideas = pd.DataFrame([
    ("Too long in New", "Process / People",
     "Do new tickets sit unassigned? Is there auto-routing and enough agents at intake?",
     "Route automatically and alert when a ticket stays unassigned."),
    ("Too long in Active", "People / Process",
     "Do agents lack the skills, access or knowledge articles for these tickets?",
     "Improve routing and add knowledge articles for common issues."),
    ("Too long in Awaiting User Info", "Process",
     "Is the customer really the delay, or is this status used to park tickets?",
     "Require a reason for waiting and send customers reminders."),
    ("Too long in Awaiting Vendor", "Process",
     "Is there an agreement with the vendor on response time?",
     "Agree a vendor response time and follow up on a schedule."),
    ("Too long in Awaiting Problem", "Process",
     "Is the linked problem record owned and being worked?",
     "Give the problem an owner and review it regularly."),
    ("Reassigned 2+ times", "Process",
     "Is there a clear escalation path and a response-time agreement (OLA)?",
     "Define the OLA and aim for correct routing the first time."),
    ("Reopened", "People",
     "Was the fix confirmed with the customer before closing?",
     "Confirm the fix before resolving."),
    ("No clear factor", "Unknown",
     "Review a sample of these tickets by hand and ask why, repeatedly.",
     "Use the Five Whys on the sample."),
], columns=["Main factor", "Category", "Question to ask", "Idea to try"])
ideas["Late tickets"] = ideas["Main factor"].map(counts).fillna(0).astype(int)
st.dataframe(ideas.sort_values("Late tickets", ascending=False), hide_index=True)
st.caption("These are ideas from standard IT service management practice. "
           "They are hypotheses to check, not proven for this data.")

st.header("Why was this ticket late?")
late_numbers = sorted(last.index[last["breached"] == 1])
pick = st.selectbox("Pick a late ticket", late_numbers)
row = last.loc[pick]
ticket_hours = stages.loc[pick]
p1, p2, p3 = st.columns(3)
p1.metric("Priority", row["priority"])
p2.metric("Times reassigned", int(row["reassignment_count"]))
p3.metric("Times reopened", int(row["reopen_count"]))
st.bar_chart(pd.DataFrame({"This ticket": ticket_hours,
                           "Typical on-time ticket": avg["On time"]}))

st.write(f"**Main factor:** {tags[pick]}")
reasons = []
for stage in STAGES:
    h, typical = ticket_hours[stage], avg.loc[stage, "On time"]
    if h >= 24 and h >= 3 * typical:
        reasons.append(f"Spent {h:.0f} hours in {stage} "
                       f"(a typical on-time ticket spends {typical:.0f}).")
if row["reassignment_count"] >= 2:
    reasons.append(f"Reassigned {int(row['reassignment_count'])} times. "
                   "Tickets reassigned 2+ times were late far more often.")
if row["reopen_count"] > 0:
    reasons.append("Reopened after the customer rejected the fix.")
if reasons:
    st.write("Factors that stand out:")
    for r in reasons:
        st.write("- " + r)
else:
    st.write("No single stage or event stands out for this ticket.")
st.caption("These are factors that go with lateness, not proven causes.")

st.header("Check a new ticket")


def choose(column, label, data=first):
    options = sorted(data[column].unique())
    common = data[column].mode()[0]
    return st.selectbox(label, options, index=options.index(common))


x, y = st.columns(2)
with x:
    ticket = {
        "contact_type": choose("contact_type", "How it was reported"),
        "location": choose("location", "Location"),
        "category": choose("category", "Category"),
    }
    ticket["subcategory"] = choose(
        "subcategory", "Subcategory", first[first["category"] == ticket["category"]])
with y:
    ticket["impact"] = choose("impact", "Impact")
    ticket["urgency"] = choose("urgency", "Urgency")
    ticket["priority"] = choose("priority", "Priority")
    ticket["assignment_group"] = choose("assignment_group", "Assigned team")

score = model.predict_proba(pd.DataFrame([ticket])[FEATURES])[0, 1]
riskier_than = (newer_scores < score).mean()
message = f"Riskier than {riskier_than:.0%} of recent tickets."
if riskier_than >= 0.9:
    st.error("High risk. " + message)
elif riskier_than >= 0.7:
    st.warning("Medium risk. " + message)
else:
    st.success("Lower risk. " + message)
st.caption("This ranks tickets by risk. It is not the chance of a breach.")
