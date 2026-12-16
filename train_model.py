"""
Shopper Spectrum - model training script
=========================================
Re-creates every artefact the Streamlit app needs from the raw dataset.

    python train_model.py                       # expects data/online_retail.csv
    python train_model.py path/to/file.csv      # or pass a custom path

Outputs (written to ./models):
    scaler.pkl                  StandardScaler fitted on log-transformed RFM
    kmeans_model.pkl            final KMeans (k = 4)
    cluster_labels.json         cluster id -> segment name
    product_recommendations.pkl item-based CF neighbours (top-N per product)
    model_metadata.json         metrics + segment summary shown on the Home page
    rfm_segments.csv            RFM table with the assigned segment per customer
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
MODELS = BASE / "models"
RANDOM_STATE = 42
K = 4                 # four business segments required by the brief
MIN_CUSTOMERS = 10    # a product must be bought by >= 10 customers to be recommended
TOP_N = 10            # neighbours stored per product (the app shows the top 5)

# StockCodes that are fees / postage / manual adjustments, not real products
NON_PRODUCT_CODES = {"POST", "DOT", "M", "BANK CHARGES", "CRUK", "D", "S", "B",
                     "AMAZONFEE", "PADS", "C2", "GIFT"}


def load_and_clean(path):
    """Step 1-2 of the brief: load the data and apply the required cleaning."""
    df = pd.read_csv(path, encoding="latin1")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df.dropna(subset=["CustomerID"])                              # missing CustomerID
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]          # cancelled invoices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]              # negative / zero values
    df = df.drop_duplicates().copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = (df["Description"].fillna("").astype(str)
                         .str.upper().str.replace(r"\s+", " ", regex=True).str.strip())
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    return df


def build_rfm(df):
    """Recency / Frequency / Monetary per customer."""
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
    ).reset_index()
    return rfm, snapshot


def label_clusters(profile):
    """Name each cluster from its average RFM values (see project brief)."""
    labels, left = {}, set(profile.index)
    hv = profile.loc[list(left), "Monetary"].idxmax();  labels[hv] = "High-Value"; left.discard(hv)
    ar = profile.loc[list(left), "Recency"].idxmax();   labels[ar] = "At-Risk";    left.discard(ar)
    rg = profile.loc[list(left), "Monetary"].idxmax();  labels[rg] = "Regular";    left.discard(rg)
    labels[left.pop()] = "Occasional"
    return {int(k): v for k, v in labels.items()}


def build_recommender(df):
    """Item-based collaborative filtering on a CustomerID x Description matrix."""
    d = df[~df["StockCode"].isin(NON_PRODUCT_CODES) & (df["Description"] != "")].copy()
    # one canonical description per StockCode (most frequent spelling)
    canon = d.groupby("StockCode")["Description"].agg(lambda s: s.value_counts().idxmax())
    d["Product"] = d["StockCode"].map(canon)
    popularity = d.groupby("Product")["CustomerID"].nunique()
    d = d[d["Product"].isin(popularity[popularity >= MIN_CUSTOMERS].index)]
    matrix = (d.pivot_table(index="CustomerID", columns="Product", values="Quantity",
                            aggfunc="sum", fill_value=0) > 0).astype(np.float32)
    sim = cosine_similarity(matrix.T.values)
    np.fill_diagonal(sim, -1)
    products = list(matrix.columns)
    recs = {}
    for i, name in enumerate(products):
        top = np.argsort(sim[i])[::-1][:TOP_N]
        recs[name] = [(products[j], round(float(sim[i, j]), 4)) for j in top]
    return matrix, sim, recs


def evaluate_recommender(matrix, sim, n_users=500, top_k=10, seed=RANDOM_STATE):
    """Leave-one-out hit-rate@k versus a 'most popular' baseline."""
    rng = np.random.default_rng(seed)
    X = matrix.values
    eligible = np.where(X.sum(1) >= 5)[0]
    users = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    sim0 = sim.copy(); np.fill_diagonal(sim0, 0)
    pop_rank = np.argsort(X.sum(0))[::-1]
    hits_cf = hits_pop = 0
    for u in users:
        owned = np.where(X[u] > 0)[0]
        held = rng.choice(owned)
        basket = owned[owned != held]
        scores = sim0[basket].sum(0); scores[basket] = -1
        hits_cf += held in np.argsort(scores)[::-1][:top_k]
        pop = [p for p in pop_rank if p not in set(basket)][:top_k]
        hits_pop += held in pop
    return {"users_tested": int(len(users)), "top_k": top_k,
            "hit_rate_item_cf": round(hits_cf / len(users), 4),
            "hit_rate_popularity_baseline": round(hits_pop / len(users), 4)}


def main(path):
    MODELS.mkdir(exist_ok=True)
    print("Loading & cleaning ...")
    df = load_and_clean(path)
    print(f"  clean rows: {len(df):,} | customers: {df.CustomerID.nunique():,}")

    # ---------- clustering ----------
    rfm, snapshot = build_rfm(df)
    X = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].values)     # tame the heavy skew
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    sil_by_k = {k: float(silhouette_score(Xs, KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)))
                for k in range(2, 9)}
    print("  silhouette by k:", {k: round(v, 3) for k, v in sil_by_k.items()})

    kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    rfm["Cluster"] = kmeans.labels_
    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    labels = label_clusters(profile)
    rfm["Segment"] = rfm["Cluster"].map(labels)
    print("  segment labels:", labels)

    joblib.dump(scaler, MODELS / "scaler.pkl")
    joblib.dump(kmeans, MODELS / "kmeans_model.pkl")
    (MODELS / "cluster_labels.json").write_text(json.dumps(labels, indent=2))
    rfm.to_csv(MODELS / "rfm_segments.csv", index=False)

    # ---------- recommender ----------
    print("Building item-based CF recommender ...")
    matrix, sim, recs = build_recommender(df)
    joblib.dump(recs, MODELS / "product_recommendations.pkl")
    rec_eval = evaluate_recommender(matrix, sim)
    print("  products:", len(recs), "| evaluation:", rec_eval)

    # ---------- metadata for the Home page ----------
    seg = (rfm.groupby("Segment").agg(Customers=("CustomerID", "count"),
           Avg_Recency=("Recency", "mean"), Avg_Frequency=("Frequency", "mean"),
           Avg_Monetary=("Monetary", "mean")).round(2))
    seg["Share_%"] = (seg["Customers"] / len(rfm) * 100).round(1)
    meta = {
        "rows_clean": int(len(df)), "customers": int(len(rfm)),
        "products_recommendable": int(len(recs)),
        "date_min": str(df.InvoiceDate.min().date()), "date_max": str(df.InvoiceDate.max().date()),
        "snapshot_date": str(snapshot.date()), "total_revenue": round(float(df.TotalAmount.sum()), 2),
        "k": K, "inertia": round(float(kmeans.inertia_), 2),
        "silhouette": round(float(silhouette_score(Xs, kmeans.labels_)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(Xs, kmeans.labels_)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(Xs, kmeans.labels_)), 2),
        "silhouette_by_k": {str(k): round(v, 4) for k, v in sil_by_k.items()},
        "recommender_eval": rec_eval,
        "segments": seg.reset_index().to_dict(orient="records"),
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    print(seg)
    print("Done - artefacts saved in", MODELS)


if __name__ == "__main__":
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "online_retail.csv"
    if not csv.exists():
        sys.exit(f"Dataset not found at {csv}. Put online_retail.csv in the data/ folder.")
    main(csv)
