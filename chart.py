import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

con = sqlite3.connect("itsm.db")
data = pd.read_sql("""
SELECT MIN(reassignment_count, 3) AS passed,
       100.0 * AVG(breached) AS late_percent
FROM incidents
GROUP BY passed
ORDER BY passed;
""", con)
con.close()

plt.bar(["0", "1", "2", "3 or more"], data["late_percent"])
plt.title("Late tickets by number of times passed around")
plt.xlabel("Times passed")
plt.ylabel("Late tickets (%)")
plt.savefig("reassign_chart.png")
plt.show()