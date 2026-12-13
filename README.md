# Moving H&M customers off the cheapest version

The objective is to get customers who always buy the cheapest version of a product type to buy a higher-priced version of that same type.

The write-up is [hm-trade-up-segmentation.html](hm-trade-up-segmentation.html). It follows the ten steps from the class tutorial: what we want, the table, the pictures, which columns form the groups, distance, K-Means, how many groups, looking at the groups, a second method, and a name plus an action for each group.

[src/segmentation.ipynb](src/segmentation.ipynb) walks through the same steps, with a short explanation before each piece of code. The scripts under `src/` are what that notebook calls.

## Data

The code reads the three competition files from the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) competition:

- `articles.csv`
- `customers.csv`
- `transactions_train.csv`

Accept the competition rules, then download those three files. Put them in `data/` next to this file, or point `HM_DATA_DIR` at the folder that holds them. The raw files and the customer-level tables are gitignored. Kaggle does not allow the competition data to be redistributed.

```powershell
pip install -r requirements.txt
$env:HM_DATA_DIR = "C:\path\to\the\three\csv\files"
python run_all.py
```

`transactions_train.csv` is about 3.5 GB and about 32 million rows. Building the customer table is the slow step. The column test then fits Gaussian mixtures to a sample of 5,000 customers, and the silhouette, Ward, and mixture checks use a sample of 8,000. K-Means itself is fit on every eligible customer.

The number of groups is written by hand after the silhouette search, in `outputs/tables/k_decision.json`:

```json
{"k": 4, "reason": "why this number, in a sentence"}
```

If that file is missing, `python run_all.py` stops after writing `outputs/tables/k_search.csv`. Put the decision in place and run it again. The copy in this repository already chooses 3 groups, with the reason. With the file present, one run rebuilds the features (unless they already exist) and refits the groups. The HTML is the written argument; refresh it if a refit changes the numbers.

## What the code decides

A purchase that is identical on date, customer, article, price, and channel is kept once. The extra copies would otherwise count as several sales. A version is an article. Its price is the median price paid for it in the remaining rows of `transactions_train.csv`. The competition price is already scaled, so every comparison is relative, not in euros. An article is a cheap version when that median is at or below the 25th percentile inside its `product_type_name`. Product types with fewer than 8 priced articles, or whose upper-quartile version costs less than 1.25 times the lower-quartile version, are left out, because there is no higher-priced version to offer. A customer is in the segmentation with at least 10 of these purchases and at least 3 product types.

Which of the candidate columns actually form the groups is not fixed in advance. `src/select_columns.py` runs the Raftery–Dean BIC comparison from class, on a sample of 5,000, seed 42.

An existing `data/eligible_customers.parquet` is reused. After the duplicate-purchase change, rebuild with `python src/build_features.py --rebuild` and then `python run_all.py`, or the groups will still be the ones fit on the uncollapsed purchases. The tables already in `outputs/` are from that earlier fit.

## Layout

- `src/segmentation.ipynb` is the notebook: the steps, with the explanation before each piece of code
- `src/build_features.py` reads the three files with DuckDB and writes one row per eligible customer
- `src/select_columns.py` draws the exploration charts and runs the column test
- `src/cluster.py` standardizes, searches the number of groups, fits K-Means, and compares Ward and a Gaussian mixture
- `src/profile.py` writes the group profiles and the pair plot
- `hm-trade-up-segmentation.html` is the write-up. It links to the figures and uses the tables in `outputs/`
- `outputs/` holds the figures and the aggregate tables that are safe to commit

`python src/build_features.py --self-test` checks the cheap-version rules on a tiny made-up catalog.
