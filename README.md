# Dataset Description

This dataset supports three-class prediction of next-day stock movement using daily price records and corporate announcements. It covers 100 A-share stocks from January 2 to December 30, 2025.

## Contents

```text
data/
|-- final/
|   `-- dataset_2025_base.csv
|-- raw/
|   `-- hs300.csv
`-- reference/
    |-- stocks_master.csv
    |-- CSI300_260123.xls
    `-- selected stocks.xls
```

- `final/dataset_2025_base.csv`: processed dataset used in the main experiments.
- `raw/hs300.csv`: CSI 300 index or market reference data.
- `reference/`: stock-level and index-level reference information.

## Main Dataset

The main dataset contains 24,185 stock-day observations for 100 stocks. It has a total size of approximately 254 MB, mainly because it includes the full text of corporate announcements.

Label distribution:

| Label     | Number of observations |
| --------- | ---------------------: |
| `neutral` |                 12,690 |
| `up`      |                  5,783 |
| `down`    |                  5,712 |

## Fields

| Field                 | Description                                                  |
| --------------------- | ------------------------------------------------------------ |
| `stock_id`            | Stock code, e.g., `000001.SZ` or `600000.SH`                 |
| `trade_date`          | Trading date in `YYYY-MM-DD` format                          |
| `open`                | Opening price                                                |
| `high`                | Highest price                                                |
| `low`                 | Lowest price                                                 |
| `close`               | Closing price                                                |
| `volume`              | Trading volume                                               |
| `amount`              | Trading turnover                                             |
| `close_t1`            | Closing price on the next trading day                        |
| `ret_t1`              | Return on the next trading day                               |
| `label_3c`            | Three-class label: `up`, `down`, or `neutral`                |
| `disclosure_fulltext` | Announcement text available around the trading date; may be empty |
| `pdf_count`           | Number of associated announcement PDFs                       |
| `need_ocr_count`      | Number of announcements requiring OCR                        |

## Usage

When used with the accompanying code, place this directory at the repository root as `data/`. The main dataset path is:

```text
data/final/dataset_2025_base.csv
```

The main data file should be read with Python, R, a database, or a CSV editor capable of handling large text fields. Opening it directly in Excel may cause performance issues or truncate long announcements.

## Important Notes

- `dataset_2025_base.csv` is a processed experimental dataset, not the original raw data.
- `close_t1` and `ret_t1` describe outcomes on the next trading day. They must not be used as input features available on the current day.
- Files under `raw/` and `reference/` provide provenance and reference information but are not necessarily direct inputs to every experiment.
- Users should verify that their use and redistribution of the data comply with the terms of the original data providers.

