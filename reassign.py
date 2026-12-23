import sqlite3
import pandas as pd

con = sqlite3.connect("itsm.db")

query = """
SELECT CASE
         WHEN reassignment_count = 0 THEN '0 times'
         WHEN reassignment_count = 1 THEN '1 time'
         WHEN reassignment_count = 2 THEN '2 times'
         ELSE '3 or more'
       END AS passed_around,
       COUNT(*) AS tickets,
       ROUND(100.0 * AVG(breached), 1) AS late_percent
FROM incidents
GROUP BY passed_around
ORDER BY passed_around;
"""
print(pd.read_sql(query, con).to_string())
con.close()