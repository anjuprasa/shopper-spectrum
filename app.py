"""
Shopper Spectrum - Streamlit app
Customer segmentation (RFM + KMeans) and item-based collaborative-filtering recommendations.
Run locally:  streamlit run app.py
"""
import difflib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODELS = BASE / "models"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

# ----------------------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    .rec-card {border:1px solid #e6e9ef; border-left:6px solid #ff4b4b; border-radius:10px;
               padding:14px 18px; margin-bottom:10px; background:#fff; color:#111827;
               box-shadow:0 1px 3px rgba(0,0,0,.06);}
    .rec-card .rank {color:#ff4b4b; font-weight:700; margin-right:10px;}
    .rec-card .score {float:right; color:#6b7280; font-size:.85rem;}
    .seg-box {border-radius:12px; padding:20px 24px; margin-top:12px; color:#111827;}
    .seg-box h3 {margin:0 0 6px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)
# Display info for every segment
SEGMENTS = {
    "High-Value": ("#e8f7ee", "#1e7e45", "🏆",
                   "Recent, frequent and big spenders - your best customers.",
                   "Reward them: VIP / loyalty perks, early access to new products, personal outreach."),
    "Regular": ("#e8f1fd", "#1b5fb4", "🙂",
                "Steady purchasers who spend a decent amount but are not premium.",
                "Grow them: bundles, cross-sell offers and incentives that increase order size."),
    "Occasional": ("#fff6e0", "#b7791f", "🛍️",
                   "Buy rarely and spend little, but have purchased fairly recently.",
                   "Nurture them: welcome series, reminders and small discounts to encourage a 2nd/3rd order."),
    "At-Risk": ("#fdeaea", "#b42318", "⚠️",
                "Have not purchased for a long time, with low frequency and spend.",
                "Win them back: reactivation emails, 'we miss you' discounts, feedback surveys."),
}


# ----------------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner=False)
def load_segmentation():
    """Load scaler + KMeans + labels. Falls back to saved centroids if the pickle can't be read."""
    labels = {int(k): v for k, v in json.loads((MODELS / "cluster_labels.json").read_text()).items()}
    scaler = joblib.load(MODELS / "scaler.pkl")
    model = joblib.load(MODELS / "kmeans_model.pkl")
    return scaler, model, labels


@st.cache_resource(show_spinner=False)
def load_recommender():
    recs = joblib.load(MODELS / "product_recommendations.pkl")
    return recs, sorted(recs.keys())


@st.cache_data(show_spinner=False)
def load_metadata():
    return json.loads((MODELS / "model_metadata.json").read_text())


def predict_segment(recency, frequency, monetary):
    """Apply the SAME transforms used in training: log1p -> StandardScaler -> KMeans."""
    scaler, model, labels = load_segmentation()
    x = np.log1p(np.array([[recency, frequency, monetary]], dtype=float))
    cluster = int(model.predict(scaler.transform(x))[0])
    return cluster, labels[cluster]


def find_matches(query, products, limit=8):
    """Exact match, then 'contains' matches, then fuzzy matches."""
    q = " ".join(query.upper().split())
    if q in products:
        return [q]
    contains = [p for p in products if q in p]
    if contains:
        return contains[:limit]
    return difflib.get_close_matches(q, products, n=limit, cutoff=0.5)


# ----------------------------------------------------------------------------- pages
def page_home():
    meta = load_metadata()
    st.title("🛒 Shopper Spectrum")
    st.subheader("Customer Segmentation & Product Recommendations in E-Commerce")
    st.write(
        "Analyse online-retail transactions to **segment customers with RFM analysis + KMeans** "
        "and recommend similar products using **item-based collaborative filtering**."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers analysed", f"{meta['customers']:,}")
    c2.metric("Clean transactions", f"{meta['rows_clean']:,}")
    c3.metric("Products recommendable", f"{meta['products_recommendable']:,}")
    c4.metric("Silhouette score", f"{meta['silhouette']:.3f}")
    st.caption(f"Data window: {meta['date_min']} to {meta['date_max']}  |  "
               f"Total revenue: £{meta['total_revenue']:,.0f}  |  Clusters (k): {meta['k']}")

    st.markdown("### Customer segments")
    seg = pd.DataFrame(meta["segments"]).set_index("Segment")
    order = [s for s in ["High-Value", "Regular", "Occasional", "At-Risk"] if s in seg.index]
    seg = seg.loc[order]
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            seg.rename(columns={"Avg_Recency": "Avg Recency (days)", "Avg_Frequency": "Avg Frequency",
                                "Avg_Monetary": "Avg Monetary (£)", "Share_%": "Share (%)"}),
        )
    with right:
        st.bar_chart(seg["Customers"])

    st.markdown("### How to use this app")
    st.markdown(
        "- **Clustering** - enter a customer's Recency, Frequency and Monetary values to find their segment.\n"
        "- **Recommendation** - type a product name and get 5 similar products.\n\n"
        "Use the sidebar to switch pages."
    )
    ev = meta.get("recommender_eval")
    if ev:
        st.info(
            f"Recommender check (leave-one-out, {ev['users_tested']} customers): item-based CF finds the "
            f"hidden product in its top {ev['top_k']} **{ev['hit_rate_item_cf']*100:.1f}%** of the time vs "
            f"**{ev['hit_rate_popularity_baseline']*100:.1f}%** for a 'most popular' baseline."
        )


def page_clustering():
    st.title("Customer Segmentation")
    st.write("Enter a customer's RFM values to predict the segment they belong to.")

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=1500.0, step=50.0, format="%.2f")

    if st.button("Predict Cluster"):
        cluster, label = predict_segment(recency, frequency, monetary)
        bg, fg, icon, desc, action = SEGMENTS.get(label, ("#f3f4f6", "#111827", "👤", "", ""))
        st.caption(f"Cluster ID: {cluster}")
        st.markdown(
            f"""<div class="seg-box" style="background:{bg}; border:1px solid {fg}33;">
                <h3 style="color:{fg};">{icon} This customer belongs to: {label}</h3>
                <p style="margin:0;">{desc}</p></div>""",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Suggested action:** {action}")

        meta = load_metadata()
        seg = pd.DataFrame(meta["segments"]).set_index("Segment")
        if label in seg.index:
            row = seg.loc[label]
            st.markdown("**Typical customer in this segment**")
            a, b, c = st.columns(3)
            a.metric("Avg Recency", f"{row['Avg_Recency']:.0f} days", f"you: {recency}", delta_color="off")
            b.metric("Avg Frequency", f"{row['Avg_Frequency']:.1f}", f"you: {frequency}", delta_color="off")
            c.metric("Avg Monetary", f"£{row['Avg_Monetary']:,.0f}", f"you: £{monetary:,.0f}", delta_color="off")


def page_recommendation():
    st.title("Product Recommender")
    recs, products = load_recommender()

    query = st.text_input("Enter Product Name", placeholder="e.g. GREEN VINTAGE SPOT BEAKER")
    clicked = st.button("Get Recommendations")

    with st.expander("Need an example? Browse product names"):
        st.write(", ".join(products[:40]) + " ...")
        st.caption(f"{len(products):,} products are available for recommendation.")

    if not clicked:
        return
    if not query.strip():
        st.warning("Please enter a product name.")
        return

    matches = find_matches(query, products)
    if not matches:
        st.error("No matching product found. Try a different keyword (e.g. 'LANTERN', 'MUG').")
        return

    exact = " ".join(query.upper().split()) in recs
    chosen = matches[0]
    if not exact:
        if len(matches) > 1:
            st.info("No exact match - showing results for the closest product. Other matches: "
                    + ", ".join(matches[1:6]))
        else:
            st.info(f"No exact match - showing results for the closest product: **{chosen}**")

    st.markdown(f"#### Customers who bought **{chosen}** also liked:")
    for i, (name, score) in enumerate(recs[chosen][:5], start=1):
        st.markdown(
            f"""<div class="rec-card"><span class="rank">#{i}</span>{name}
                <span class="score">similarity {score:.2f}</span></div>""",
            unsafe_allow_html=True,
        )


# ----------------------------------------------------------------------------- router
PAGES = {"Home": page_home, "Clustering": page_clustering, "Recommendation": page_recommendation}

with st.sidebar:
    st.markdown("## 🛒 Shopper Spectrum")
    choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.caption("RFM + KMeans segmentation\n\nItem-based collaborative filtering")

PAGES[choice]()
