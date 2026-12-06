
import mysql.connector

# Establish connection with MySQL
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="world"
)

if conn.is_connected():
    print("Successfully connected to MySQL database!")

# Close the connection
conn.close()
print("MySQL connection closed.")
