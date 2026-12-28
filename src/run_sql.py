import sqlite3
from pathlib import Path

import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_churn.csv")

# Create SQLite database
conn = sqlite3.connect("data/processed/churnsense.db")

# Import customer data into SQL table
df.to_sql(
    "customers",
    conn,
    if_exists="replace",
    index=False
)

print("Database created successfully")

# Read SQL queries
sql_file = Path("sql/customer_analysis.sql")
queries = sql_file.read_text().split(";")

# Create reports folder
Path("reports/sql").mkdir(parents=True, exist_ok=True)

# Execute SQL queries
for i, query in enumerate(queries, start=1):

    if not query.strip():
        continue

    result = pd.read_sql_query(query, conn)

    print(f"\n===== BUSINESS QUERY {i} =====")
    print(result.to_string(index=False))

    # Export results
    result.to_csv(
        f"reports/sql/query_{i}.csv",
        index=False
    )

conn.close()

print("\nSQL business analysis completed successfully")