# House Price Regression — Team 9

**Information, model complexity, and generalization**

An English research blog and reproducibility companion for our regression project.

**Authors:** Ambrose Zhang, Jiajun Ke, and Yushan Weng.

## Read the study

- [Research blog](https://zwc20011017-cloud.github.io/house-price-regression-team9/)
- [Article in Markdown](blog.md)
- [Complete report in Word](downloads/House_Price_Final_Report_EN.docx)
- [Saved evidence and provenance](evidence/README.md)
- [Analysis source and reproduction instructions](analysis/README.md)

## Research questions

1. Does additional housing information improve a transparent three-variable baseline?
2. With the expanded inputs fixed, do regularization or nonlinear models improve predictions further?
3. Do the gains persist when a neighborhood is absent from training?

The analysis uses 1,460 labeled Ames housing sales from Kaggle: 1,168 development observations with five shared folds and 292 reserved observations for the completed final assessment. The random seed is 2026.

## Main findings

On the final holdout, expanded OLS reduced log-RMSE from **0.2102 to 0.1702** and dollar MAE from **$26,566 to $20,377**. Paired bootstrap intervals supported this improvement. GAM had the lowest observed errors (**0.1600** and **$19,597**), but its paired intervals against expanded OLS included zero. Leave-one-neighborhood-out development analysis revealed a separate transfer limitation.

The article distinguishes fixed-input OOF results, nested selection, geographic sensitivity, and the final holdout. It also documents retrospective Task A diagnostics, the development-only six-predictor secondary model, and the team's critical use of AI.

## Repository contents

| Path | Contents |
| --- | --- |
| `index.html` | Buildless, responsive research blog |
| `blog.md` | Editable Markdown article |
| `assets/` | Local figures, equation images, and styling |
| `evidence/` | Aggregate result tables and evidence-verification material |
| `analysis/` | Source notebook, supporting code, and instructions for a data-backed run |
| `downloads/` | Complete editable report |

The original Kaggle data, fitted models, and individual-sale prediction exports are not distributed here. The analysis instructions explain how to obtain the required `train.csv` and `data_description.txt`, and distinguish verification of saved summaries from a full model recomputation.

## Edit the blog

The website uses ordinary HTML, CSS, images, and local equation SVGs. It requires no package installation or framework build. Edit `index.html` for the website and keep `blog.md` aligned with substantive changes. Retain the qualifications accompanying the evidence when summarizing results.

For a local preview, run `python -m http.server 8000` from this directory and open `http://localhost:8000/`.

GitHub Pages should publish the root of the `main` branch. The `.nojekyll` file tells Pages to serve these static files directly.

## Data and attribution

The data source is [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), derived from the Ames housing dataset described by Dean De Cock (2011). Follow the data provider's access and use terms. Literature and software references appear in the article.

This repository records a course research project and its December 3, 2026 analysis snapshot. The public results are predictive evidence within that study's scope; they are not causal estimates or a deployed property-valuation service.
