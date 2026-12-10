# Day 34 – Handling Date and Time

This folder contains practical implementations of date and time feature extraction using Pandas.

## Topics Covered

1. Loading and exploring date-time datasets
2. Converting dates and extracting years
3. Extracting month numbers and month names
4. Extracting days and weekdays
5. Extracting week numbers, quarters and semesters
6. Calculating elapsed time between dates
7. Extracting hours, minutes and seconds
8. Calculating time differences in seconds, minutes and hours

## Folder Structure

```text
19-handling-date-and-time/
├── exercises/
│   ├── 01_load_and_explore_datasets.py
│   ├── 02_convert_dates_and_extract_year.py
│   ├── 03_extract_month.py
│   ├── 04_extract_day_and_weekday.py
│   ├── 05_extract_week_quarter_semester.py
│   ├── 06_calculate_elapsed_time_between_dates.py
│   ├── 07_extract_time_components.py
│   └── 08_calculate_time_differences.py
├── reference/
│   ├── working-with-dates-and-time.ipynb
│   └── readme.md
├── orders.csv
├── messages.csv
└── README.md
```

## Requirements

Install the required libraries:

```bash
pip install pandas numpy
```

## Running an Exercise

Run commands from the repository root:

```bash
python .\19-handling-date-and-time\exercises\01_load_and_explore_datasets.py
```

Change the filename to run another exercise.

## Datasets

- `orders.csv` – Used for date-based feature extraction.
- `messages.csv` – Used for time-based feature extraction.

## Learning Objectives

- Convert string columns into datetime format.
- Extract useful date and time components.
- Identify weekends, quarters and semesters.
- Calculate elapsed time and time differences.
- Create useful features from date-time columns.
