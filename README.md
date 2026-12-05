# Olist Delivery Risk

**A leakage-aware ML prototype for identifying Brazilian marketplace orders at risk of arriving after the promised delivery date.**

The project uses the public [Brazilian E-Commerce dataset by Olist on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), version 2. Kaggle metadata lists **CC BY-NC-SA 4.0**. The project is intended for non-commercial learning and portfolio use. The original CSVs are not included; download them from Kaggle and keep their attribution and license. This repository's code and text are provided under MIT; the dataset and dataset-derived result tables are not relicensed as MIT.

## Problem and target

At checkout, estimate whether a delivered order will arrive after its promised date. The label is `1` when `order_delivered_customer_date > order_estimated_delivery_date`. The target is defined only for orders whose final status is `delivered` and whose actual and estimated delivery timestamps are present. Canceled, unavailable, and not-yet-delivered orders are excluded because this dataset cannot tell whether they eventually arrived late.

This is a retrospective risk-ranking prototype, not a production service. The 2016–2018 data is old and non-commercially licensed. The experiment asks whether order, item, product-category, customer-state, seller-state, calendar, and promised-lead-time fields known at checkout can rank late-delivery risk for a later period.

## Leakage controls

- Split by purchase time: training before 2018-04-01; validation from 2018-04-01 through 2018-06-30; final test from 2018-07-01 onward.
- Pick model settings and the F1 operating threshold on validation only. The final test is evaluated once after model selection.
- Exclude actual delivery dates, carrier handoff, order approval, review, payment, raw customer/order/product/seller IDs, and any post-checkout aggregates from predictors.
- Use item, product, customer state, seller state, checkout timestamp, shipping deadline, and estimated delivery promise fields. The estimated delivery promise is treated as available to the customer at checkout.
- Preprocessing is fitted inside each scikit-learn pipeline on training data only. Unseen categories are handled by the encoders.

## Dataset and attribution

Olist's Kaggle dataset contains linked tables for orders, items, products, customers, sellers, payments, reviews, and geolocation. This experiment uses only the original orders, items, products, customers, sellers, and category-translation tables. The late-delivery outcome is derived from the two delivery timestamps; payment, review, and geolocation data are not used.

Kaggle source: [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Attribution: **Olist, Brazilian E-Commerce Public Dataset, Kaggle.** License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Setup

1. Download the dataset from Kaggle and extract its CSV files into `data/raw/`.
2. Install dependencies and run the experiment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py
```

The run writes compact aggregate metrics to `data/processed/` and a local serialized model to `artifacts/`. Raw CSVs and model binaries are gitignored. To run the narrative notebook after the scripts have completed:

```bash
jupyter nbconvert --to notebook --execute notebooks/delivery_risk.ipynb \
  --output delivery_risk.executed.ipynb --output-dir /tmp
```

## Modeling approach

The order-level feature table aggregates order-item prices, freight, number of items/products/sellers, shipping deadlines, product weight and volume, and primary product category/seller state. Calendar fields and the promised delivery lead time are derived from the purchase timestamp and estimated delivery date. Identifiers are used only to join tables and are then excluded.

A prior-probability baseline is compared with regularized logistic regression and histogram gradient boosting. Logistic regularization and tree leaf count are selected by validation average precision. The probability threshold that maximizes validation F1 is fixed before the test evaluation. Average precision is emphasized because late deliveries are the minority class; ROC-AUC, Brier score, precision, recall, F1, and top-decile capture provide complementary views.

## Results on Kaggle dataset version 2

The feature build retained 96,470 delivered orders with complete timestamps. Chronological cohorts:

| Period | Orders | Late-delivery rate |
|---|---:|---:|
| Train (through 2018-03-31) | 64,320 | 9.16% |
| Validation (2018-04-01 to 2018-06-30) | 19,643 | 5.09% |
| Test (2018-07-01 onward, with observed delivery) | 12,507 | 7.48% |

Logistic regression with `C=1` was selected on validation average precision (0.130) over the promise-only baseline (0.064), other regularization settings, and histogram gradient boosting. On the untouched test period, the selected model achieved **average precision 0.121**, compared with the test prevalence baseline of **0.075**; ROC-AUC was **0.647**. At the F1 threshold selected on validation (0.112), test precision was **15.6%**, recall **12.1%**, and F1 **0.136**. The highest-risk 10% of test orders contained **16.5%** of all late orders (12.3% precision, 1.64× the test prevalence).

This is a modest ranking signal, not a strong operational model. Late-rate drift across periods is material; the validation period was 5.09% late, versus 9.16% in training and 7.48% in test. The model's Brier score (0.0691) was only slightly better than the prior baseline (0.0695), so predicted probabilities are not presented as calibrated risk estimates. Results are in `data/processed/`; the model itself is saved locally under ignored `artifacts/`.

## Limitations

- The target applies only to delivered orders with complete timestamps; it does not estimate cancellation or non-delivery risk.
- Removing orders without a final delivery outcome can select a more mature subset of the latest purchase period.
- The dataset is historical (2016–2018), from one Brazilian marketplace, and licensed for non-commercial use.
- The source does not document whether each estimated date was always visible to the buyer at checkout; this project treats it as the customer-facing promise. Results should be rechecked if that assumption is not valid for the source process.
- This project demonstrates a retrospective model, not an intervention or causal effect. A platform would need prospective validation, current data, decision-cost estimates, and monitoring before acting on predictions.
