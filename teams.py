import sqlite3
import pandas as pd

con = sqlite3.connect("itsm.db")

query = """
SELECT assignment_group AS team,
       COUNT(*) AS tickets,
       ROUND(100.0 * AVG(breached), 1) AS late_percent
FROM incidents
GROUP BY assignment_group
HAVING COUNT(*) >= 100
ORDER BY late_percent DESC
LIMIT 10;
"""
print(pd.read_sql(query, con).to_string())
con.close()
