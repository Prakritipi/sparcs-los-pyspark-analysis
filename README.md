# sparcs-los-pyspark-analysis
Hospital length of stay with PySpark
This repository holds the notebook, code listing and report for a PySpark analysis of the 2023 SPARCS De-Identified hospital inpatient discharge file, published by the New York State Department of Health.

**Dataset (direct CSV link):** https://health.data.ny.gov/api/v3/views/46xm-urtu/export.csv
**Dataset page:** https://health.data.ny.gov/d/46xm-urtu

The notebook downloads about 947 MB, so the first run spends a few minutes on the download. It then draws a random sample of 20,000 rows with seed 42.

## Contents

- `sparcs_los_pyspark_bigdataAsign_final.ipynb`: the notebook. Run it on Google Colab, or in a local Jupyter setup with Python 3.11 or newer.
- `code/sparcs_notebook_code.py`: the code cells of the notebook, as text, in order.
- `requirements.txt`: the Python package used (PySpark 4.3.0).
- `report/`: the report as LaTeX source, PDF and Word file, with its figures and table images.

## How to run

1. Open the notebook in Google Colab and run the cells from the top.
2. The first cell installs Java 17 and PySpark. The later cells clean the sample, fit the models, cluster the hospitals and time the steps.
3. The notebook writes 19 CSV files for Tableau and zips them as `tableau_csv.zip`.

The CSV files from the Colab run are not stored in this repository.
