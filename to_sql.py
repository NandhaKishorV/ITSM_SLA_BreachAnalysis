import sqlite3
import pandas as pd

# 1. open the file
df = pd.read_csv("incident_event_log.csv", na_values="?", low_memory=False)

# 2. turn date text into real dates
for c in ["opened_at", "resolved_at", "closed_at", "sys_updated_at"]:
    df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")

# 3. keep only the latest row of each ticket
last = df.sort_values(["number", "sys_mod_count"]).groupby("number").tail(1).copy()

# 4. mark late tickets: 1 = late, 0 = on time
last["breached"] = (~last["made_sla"].astype(bool)).astype(int)

# 5. save into a small database
con = sqlite3.connect("itsm.db")
last.to_sql("incidents", con, if_exists="replace", index=False)

# 6. ask a question in SQL
query = """
SELECT priority,
       COUNT(*) AS tickets,
       ROUND(100.0 * AVG(breached), 1) AS late_percent
FROM incidents
GROUP BY priority
ORDER BY priority;
"""
print(pd.read_sql(query, con))
con.close()