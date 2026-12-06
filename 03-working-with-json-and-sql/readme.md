
# Day 16 - Working with JSON and SQL

This folder contains practical implementations from Day 16 of the CampusX 100 Days of Machine Learning course.

## Topics Covered

### 1. Working with JSON
- Reading a local JSON file using `pd.read_json()`.
- Reading JSON data directly from a URL.
- Converting JSON data into a Pandas DataFrame.

### 2. Working with SQL
- Connecting Python to a MySQL database.
- Using `mysql.connector` to establish a database connection.
- Executing SQL queries using `pd.read_sql_query()`.
- Loading SQL query results into a Pandas DataFrame.

## Folder Structure

```text
03-working-with-json-and-sql/
│
├── data/
│   └── train.json
│
├── exercises/
│   ├── 01_read_local_json.py
│   ├── 02_read_json_from_url.py
│   ├── 03_connect_to_mysql.py
│   └── 04_read_sql_query.py
│
└── README.md
```

## Exercises

| File | Description |
|---|---|
| `01_read_local_json.py` | Read a local JSON file |
| `02_read_json_from_url.py` | Read JSON data from an API |
| `03_connect_to_mysql.py` | Connect Python to MySQL |
| `04_read_sql_query.py` | Load SQL query results into Pandas |

## Requirements

- Python
- Pandas
- MySQL Server
- MySQL Connector for Python

Install the Python dependencies:

```bash
pip install pandas mysql-connector-python
```

## MySQL Database Setup

The SQL exercises use the `world` database and its `countrylanguage` table.

The database must be installed and configured locally before running the SQL exercises.

## Learning Resources

- [CampusX Day 16 Video](https://www.youtube.com/watch?v=fFwRC-fapIU)
- [Pandas read_json Documentation](https://pandas.pydata.org/docs/reference/api/pandas.read_json.html)
- [Pandas read_sql_query Documentation](https://pandas.pydata.org/docs/reference/api/pandas.read_sql_query.html)
- [MySQL World Database](https://www.kaggle.com/datasets/busielmorley/worldcities-pop-lang-rank-sql-create-tbls)
- [XAMPP](https://www.apachefriends.org/)

---

Part of my hands-on implementation of the CampusX 100 Days of Machine Learning course.
