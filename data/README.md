# Data

The raw data file is **not committed** (see `.gitignore`). Expected path:

    data/bank-additional.csv        (4,119 rows, 21 columns, separator ";")

## Get it

**Automatic:** `python download_data.py`
(copies from a local `BankDataset/` folder if present, otherwise downloads from UCI).

**Manual:**
1. Go to https://archive.ics.uci.edu/dataset/222/bank+marketing and click *Download*.
2. Unzip it. It contains a **nested** `bank-additional.zip` - unzip that as well.
3. Copy `bank-additional/bank-additional.csv` into this folder.

Use **only** `bank-additional.csv` (the 10% subset). Do **not** use `bank-additional-full.csv`
(41,188 rows) - the code asserts the 4,119 x 21 shape and will stop otherwise.

## Citation
Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank
telemarketing. *Decision Support Systems*, 62, 22-31.
