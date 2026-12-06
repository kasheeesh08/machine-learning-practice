# Day 15 – Working with CSV Files

This directory contains practical implementations of the CSV handling concepts covered in Day 15 of the CampusX 100 Days of Machine Learning course.

The exercises demonstrate how to read, process, configure, and handle CSV datasets using Pandas.

## Project Structure

```text
02-working-with-csv/
│
├── data/
│   ├── aug_train.csv
│   ├── IPL Matches 2008-2020.csv
│   ├── movie_titles_metadata.tsv
│   ├── test.csv
│   └── zomato.csv
│
├── exercises/
│   ├── 01_import_pandas.py
│   ├── 02_read_local_csv.py
│   ├── 03_read_csv_from_url.py
│   ├── 04_separator_parameter.py
│   ├── 05_index_column.py
│   ├── 06_header_parameter.py
│   ├── 07_select_columns.py
│   ├── 08_squeeze_parameter.py
│   ├── 09_skiprows_nrows.py
│   ├── 10_encoding_parameter.py
│   ├── 11_skip_bad_lines.py
│   ├── 12_dtype_parameter.py
│   ├── 13_date_parsing.py
│   ├── 14_converters.py
│   ├── 15_na_values.py
│   └── 16_chunking_large_datasets.py
│
└── README.md
```

## Exercises Covered

| No. | Topic | Concepts |
|---|---|---|
| 01 | Importing Pandas | Pandas installation and import |
| 02 | Reading Local CSV | `pd.read_csv()` |
| 03 | Reading CSV from URL | Requests, StringIO |
| 04 | Separator Parameter | `sep` |
| 05 | Index Column | `index_col` |
| 06 | Header Parameter | `header` |
| 07 | Selecting Columns | `usecols` |
| 08 | Squeeze Parameter | DataFrame to Series |
| 09 | Row Selection | `nrows` |
| 10 | Encoding | `encoding` |
| 11 | Skipping Bad Lines | `on_bad_lines` |
| 12 | Data Types | `dtype` |
| 13 | Date Parsing | `parse_dates` |
| 14 | Converters | `converters` |
| 15 | Missing Values | `na_values` |
| 16 | Large Datasets | `chunksize` |

## Technologies Used

- Python
- Pandas
- Requests

## How to Run

Run any exercise from the repository root:

```bash
python 02-working-with-csv/exercises/01_import_pandas.py
```

Replace the filename with the exercise you want to execute.

## Notes

- Modern Pandas-compatible syntax is used where older parameters have been deprecated or removed.
- Exercise 11 requires the additional `BX-Books.csv` dataset, which was not included in the supplied dataset collection.
- Dataset paths are resolved relative to the exercise files.

## Learning Resource

CampusX – 100 Days of Machine Learning

Day 15: Working with CSV Files
