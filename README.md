# 🛒 Shopper Spectrum
**Customer Segmentation and Product Recommendations in E-Commerce**

A Streamlit app built on the Online Retail transaction data (UK-based online store, Dec 2022 – Dec 2023, 392K clean transactions, 4,338 customers).

| Module | What it does | Technique |
|---|---|---|
| **Customer Segmentation** | Enter Recency, Frequency and Monetary values → predicts *High-Value / Regular / Occasional / At-Risk* | RFM + log transform + StandardScaler + **KMeans (k=4)** |
| **Product Recommendation** | Enter a product name → 5 similar products | **Item-based collaborative filtering** (CustomerID × Product matrix, cosine similarity) |

## Results
* KMeans k=4 — silhouette **0.338**, Davies-Bouldin 1.01 (k chosen with elbow + silhouette)
* Recommender leave-one-out hit-rate@10: **19.8 %** vs 5.2 % for a "most popular" baseline

## Project structure
```
shopper-spectrum/
├── app.py                         # Streamlit app (Home / Clustering / Recommendation)
├── train_model.py                 # rebuilds every file in models/ from the raw CSV
├── requirements.txt
├── models/
│   ├── scaler.pkl                 # StandardScaler
│   ├── kmeans_model.pkl           # final KMeans model
│   ├── cluster_labels.json        # cluster id -> segment name
│   ├── product_recommendations.pkl# top-10 similar products for 2,773 products
│   ├── model_metadata.json        # metrics & segment summary (Home page)
│   └── rfm_segments.csv           # every customer's RFM + segment
├── data/                          # put online_retail.csv here (not committed)
└── README.md
```
The two Google Colab notebooks (EDA and model building) are kept separately from this project folder.

## Run locally in VS Code
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
The app works immediately because the trained files are already in `models/`.

### Re-training (optional)
Put `online_retail.csv` in `data/`, then:
```bash
python train_model.py
```

## Push to GitHub
```bash
git init
git add .
git commit -m "Shopper Spectrum: RFM segmentation + product recommender"
git branch -M main
git remote add origin https://github.com/<your-username>/shopper-spectrum.git
git push -u origin main
```

## Deploy on Streamlit Community Cloud
1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **New app** → pick the repo, branch `main`, main file `app.py`.
3. Click **Deploy**.

## Using the app
* **Clustering page:** e.g. Recency 5, Frequency 30, Monetary 15000 → *High-Value*; Recency 250, Frequency 1, Monetary 150 → *At-Risk*.
* **Recommendation page:** e.g. `GREEN VINTAGE SPOT BEAKER`. Partial / lower-case names work too (closest match is used).

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib / Seaborn · Streamlit · Joblib
