# Day 33 – Handling Mixed Variables

This folder contains practical implementations of extracting numerical and categorical information from mixed variables using the Titanic dataset.

## Topics Covered

1. Extracting numerical and categorical parts from the number column
2. Extracting numerical and categorical parts from the Cabin column
3. Extracting numerical and categorical parts from the Ticket column
4. Exploring unique ticket categories

## Folder Structure

```text
18-handling-mixed-variables/
├── exercises/
│   ├── 01_extract_numerical_and_categorical_parts.py
│   ├── 02_extract_cabin_parts.py
│   ├── 03_extract_ticket_parts.py
│   └── 04_explore_ticket_categories.py
├── reference/
│   ├── day33.ipynb
│   └── readme.md
├── titanic.csv
└── README.md
```

## Requirements

Install the required libraries:

```bash
pip install pandas numpy matplotlib
```

## Running an Exercise

Run commands from the repository root:

```bash
python .\18-handling-mixed-variables\exercises\01_extract_numerical_and_categorical_parts.py
```

Change the filename to run another exercise.

## Dataset

The exercises use the Titanic dataset (`titanic.csv`).

## Learning Objectives

- Extract numerical values from mixed variables.
- Extract categorical information from strings.
- Work with string operations and regular expressions in Pandas.
- Explore unique categories in mixed-variable columns.
