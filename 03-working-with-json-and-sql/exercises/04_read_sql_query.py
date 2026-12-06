
import pandas as pd
import mysql.connector

# Connect to MySQL database
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="world"
)

# Execute SQL query and load results into DataFrame
df = pd.read_sql_query(
    "SELECT * FROM countrylanguage",
    conn
)

# Display the DataFrame
print(df)

# Display basic information
print("\nDataset shape:", df.shape)
print("\nDataset information:")
df.info()

# Close the connection
conn.close()
