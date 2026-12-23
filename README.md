# ITSM Incident Intelligence

Predicts which IT incidents are at risk of breaching their SLA, using a public ServiceNow incident log (24,918 incidents, 141,712 events).

## Findings
- 36.6% of incidents breached SLA.
- Critical and High priority incidents almost always breached.
- Incidents reassigned 3 or more times breached 75% of the time, against 22% for those never reassigned. This is a link, not proof of cause.

- Late tickets lost time at every stage. On average a late ticket spent about 146 hours in Active, 130 in Awaiting User Info and 107 in New, against 5, 3 and 7 hours for on-time tickets.
- Tagging each late ticket with the stage where it lost the most extra time (a Pareto-style analysis): Active 31%, Awaiting User Info 29%, New 23%, no clear factor 13%.
- The more teams a ticket touched, the more often it was late: 26% for 1 team, 78% for 4 or more.
- Only 368 tickets changed priority after opening, but 86% of them were late. Most were raised to a higher priority, which has a tighter deadline.

## Dashboard
KPI cards, breach rates by priority and reassignment, a stage-time comparison, main-factor and handoff analysis, a per-ticket "why was this late" view, a table of things to check next, and a risk check for a new ticket.

The "things to check" table comes from standard IT service management practice. It lists hypotheses, not proven causes. The 24-hour and 3x cutoffs used to tag factors are my own choice.

## Model
- Uses only fields from each incident's first logged row, to limit leakage.
- Trained on incidents opened before May 2016 and tested on later ones.
- Logistic regression: ROC-AUC 0.771. Random forest: 0.782. I kept logistic regression because it is simpler and performs about the same.
- Among the riskiest 10% of test incidents, 63% breached, against 23% across all test incidents.

## Limitations
- The first logged row is not always the true opening state (some are already resolved).
- Most incidents are from March to May 2016.
- The two models were compared on the test set, so it is not a fully fresh test.
- The dashboard shows a risk ranking, not a probability.
- The data has no pause rules, timer settings or team workload, so causes behind the patterns cannot be confirmed.

## Run it
1. Download `incident_event_log.csv` from the UCI link below into this folder.
2. `pip install -r requirements.txt`
3. `python to_sql.py`
4. `python -m streamlit run app.py`

## Data
Amaral, C., Fantinato, M., & Peres, S. (2018). Incident management process enriched event log. UCI Machine Learning Repository. https://doi.org/10.24432/C57S4H (CC BY 4.0)
