"""
vendor.py  — Streamlit Dashboard for Darknet Market Dataset

- Upload JSON/CSV (~25MB supported)
- Search vendors, filter by country, browse products
- Vendor detail view and product view
- Basic ML analysis: TF-IDF + KMeans clustering on product descriptions
- Pie charts and vendor contribution charts

Notes:
- Requirements: streamlit, pandas, numpy, scikit-learn, plotly, pycountry
- Run with: streamlit run vendor.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
from io import StringIO
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import pycountry

st.set_page_config(layout="wide", page_title="Darknet Marketplace Dashboard")

# ---------- Helper functions ----------
@st.cache_data
def load_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith('.json'):
        try:
            df = pd.read_json(uploaded_file)
        except ValueError:
            # fallback: try read as lines
            uploaded_file.seek(0)
            df = pd.read_json(uploaded_file, lines=True)
    else:
        df = pd.read_csv(uploaded_file)
    return df

@st.cache_data
def normalize_columns(df):
    df = df.copy()
    # Trim column names
    mapping = {c: c.strip() for c in df.columns}
    df.rename(columns=mapping, inplace=True)

    # Ensure expected columns exist
    expected_cols = [
        "Product Name","Product Link","Vendor Name","Vendor Profile Link","Price (USD)",
        "Crypto Prices","Serial Number","Description","Product Rating","Rating Count",
        "Vendor Feedback (%)","Vendor Sales","Sales Policy","URL","Image URL"
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = ""

    # Clean numeric-like columns
    def clean_int(x):
        try:
            if pd.isna(x) or x == "":
                return 0
            sx = str(x)
            sx = re.sub(r"[^0-9]", "", sx)
            return int(sx) if sx != "" else 0
        except:
            return 0

    df['Vendor Sales'] = df['Vendor Sales'].apply(clean_int)

    def parse_price(x):
        try:
            s = str(x)
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s.replace(',', ''))
            return float(m.group(1)) if m else np.nan
        except:
            return np.nan

    df['Price_USD'] = df['Price (USD)'].apply(parse_price)
    df['Description'] = df['Description'].fillna("")
    df['Product Name'] = df['Product Name'].fillna("")
    # Ensure serial number exists for counts
    if 'Serial Number' not in df.columns:
        df['Serial Number'] = range(1, len(df) + 1)
    return df

@st.cache_data
def build_country_list():
    countries = [c.name for c in pycountry.countries]
    extras = ['UK','U.S.','US','USA','United States','Russia']
    countries.extend(extras)
    countries = sorted(list(set([c for c in countries if c and len(c) > 1])))
    return countries

@st.cache_data
def detect_country(text, countries):
    txt = str(text).lower()
    found = set()
    for c in countries:
        if len(c) < 3:
            # handle short forms separately
            if c.lower() in txt:
                found.add(c)
            continue
        if c.lower() in txt:
            found.add(c)
    return "; ".join(sorted(found)) if found else "Unknown"

@st.cache_data
def add_country_column(df):
    countries = build_country_list()
    df = df.copy()
    df['Detected Country'] = df.apply(lambda r: detect_country(
        r.get('Description','') + ' ' + r.get('Sales Policy','') + ' ' + str(r.get('URL','')),
        countries
    ), axis=1)
    return df

@st.cache_data
def cluster_descriptions_for_texts(texts, n_clusters=6):
    """
    Cluster a list/Series of texts and return labels, vectorizer, kmeans.
    This function expects at least a few texts with length > 0.
    """
    texts = [str(t) for t in texts]
    # Ensure there is enough unique content:
    nonempty_texts = [t for t in texts if t.strip()]
    if len(nonempty_texts) < 2:
        raise ValueError("Not enough non-empty text to cluster")

    # Limit max features to avoid blowups for very large datasets
    vectorizer = TfidfVectorizer(max_df=0.85, min_df=1, stop_words='english', ngram_range=(1,2), max_features=5000)
    X = vectorizer.fit_transform(texts)
    # If n_clusters is more than samples, reduce it
    n_samples = X.shape[0]
    n_clusters = int(min(n_clusters, max(2, n_samples // 2)))
    # Use scikit-learn KMeans
    # n_init='auto' for newer sklearn; older versions accept int. We'll send int fallback.
    try:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    except TypeError:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    return labels, vectorizer, kmeans

# ---------- UI ----------
st.title("Darknet Marketplaces — Interactive Dashboard")
st.markdown("Upload your scraped dataset (JSON array or CSV). File size up to ~25MB is supported.")

uploaded_file = st.file_uploader("Upload dataset (JSON or CSV)", type=['json','csv'])

if uploaded_file is not None:
    with st.spinner("Loading dataset…"):
        raw_df = load_file(uploaded_file)
        df = normalize_columns(raw_df)
        df = add_country_column(df)

    # Sidebar
    st.sidebar.header("Filters & Search")
    search_vendor = st.sidebar.text_input("Search vendor (name contains)")

    country_options = sorted(df['Detected Country'].unique().tolist())
    country_options.insert(0, 'All')
    selected_country = st.sidebar.selectbox("Filter by detected country", country_options, index=0)

    product_search = st.sidebar.text_input("Search product (name or description contains)")

    # Apply filters
    filtered = df.copy()
    if selected_country and selected_country != 'All':
        filtered = filtered[filtered['Detected Country'] == selected_country]
    if search_vendor:
        filtered = filtered[filtered['Vendor Name'].str.contains(search_vendor, case=False, na=False)]
    if product_search:
        filtered = filtered[
            filtered['Product Name'].str.contains(product_search, case=False, na=False) |
            filtered['Description'].str.contains(product_search, case=False, na=False)
        ]

    left_col, right_col = st.columns([1, 3])
    with left_col:
        st.subheader("Vendors")
        vendors = filtered.groupby('Vendor Name').agg({
            'Serial Number':'count',
            'Vendor Sales':'sum',
            'Price_USD':'mean'
        }).reset_index()
        vendors = vendors.sort_values(by='Vendor Sales', ascending=False)
        vendor_list = vendors['Vendor Name'].tolist()
        vendor_choice = st.selectbox("Choose vendor (from filtered list)", options=['-- Select --'] + vendor_list)
        st.markdown("**Summary**")
        st.write(f"Total vendors in view: {vendors.shape[0]}")
        st.write(f"Total product listings in view: {filtered.shape[0]}")

    if vendor_choice and vendor_choice != '-- Select --':
        vendor_df = df[df['Vendor Name'] == vendor_choice].reset_index(drop=True)
        with right_col:
            st.header(f"Vendor: {vendor_choice}")
            meta = {
                'Vendor Name': vendor_choice,
                'Vendor Sales (sum)': int(vendor_df['Vendor Sales'].sum()),
                'Number of Listings': int(vendor_df.shape[0]),
                'Average Price (USD)': float(vendor_df['Price_USD'].mean()) if not np.isnan(vendor_df['Price_USD'].mean()) else 'N/A',
                'Vendor Feedback (%)': vendor_df['Vendor Feedback (%)'].iloc[0] if 'Vendor Feedback (%)' in vendor_df.columns else 'N/A',
                'Detected Country(s)': ", ".join(sorted(vendor_df['Detected Country'].unique()))
            }
            st.json(meta)

            # Products table
            st.subheader("Products by vendor")
            prod_cols = ['Product Name','Price (USD)','Price_USD','Crypto Prices','Product Rating','Rating Count','Vendor Sales','URL']
            present_cols = [c for c in prod_cols if c in vendor_df.columns]
            st.dataframe(vendor_df[present_cols].reset_index(drop=True))

            # Vendor product counts pie
            st.subheader("Vendor contribution and product breakdown")
            top_products = vendor_df.groupby('Product Name').agg({'Serial Number':'count'}).reset_index().rename(columns={'Serial Number':'Count'})
            if top_products.shape[0] > 0:
                fig_p = px.pie(top_products.sort_values('Count', ascending=False).head(10),
                               names='Product Name', values='Count', title='Top product counts (top 10)')
                st.plotly_chart(fig_p, use_container_width=True)

            # Price contribution pie
            price_contrib = vendor_df.groupby('Product Name').agg({'Price_USD':'sum'}).reset_index()
            if price_contrib['Price_USD'].sum() > 0 and price_contrib.shape[0] > 0:
                fig_price = px.pie(price_contrib.sort_values('Price_USD', ascending=False).head(10),
                                   names='Product Name', values='Price_USD', title='Price contribution by product (top 10)')
                st.plotly_chart(fig_price, use_container_width=True)

            # Sample descriptions
            st.subheader("Sample descriptions")
            for i, row in vendor_df.head(5).iterrows():
                st.markdown(f"**{row['Product Name']}**")
                st.write(row['Description'][:800] + ("..." if len(row['Description']) > 800 else ""))

            # ML: clustering on vendor products (safe handling)
            st.subheader("ML analysis (clustering product descriptions)")
            try:
                # Combine texts
                vendor_texts = (vendor_df['Product Name'].fillna("") + "\n" + vendor_df['Description'].fillna("")).astype(str).tolist()
                # decide clusters: at most 6, and not more than number of samples // 2
                suggested_clusters = min(6, max(2, vendor_df.shape[0] // 2))
                # Only attempt clustering if there are >=2 non-empty descriptions
                nonempty_count = sum(1 for t in vendor_texts if t.strip())
                if nonempty_count < 2 or vendor_df.shape[0] < 2:
                    st.info("Not enough product descriptions for clustering for this vendor.")
                else:
                    labels, vectorizer, kmeans = cluster_descriptions_for_texts(vendor_texts, n_clusters=suggested_clusters)
                    vendor_df['cluster'] = labels
                    cluster_counts = vendor_df['cluster'].value_counts().sort_index()
                    cluster_df = pd.DataFrame({'cluster': cluster_counts.index, 'count': cluster_counts.values})
                    fig_c = px.bar(cluster_df, x='cluster', y='count', title='Cluster counts (vendor)')
                    st.plotly_chart(fig_c, use_container_width=True)

                    st.markdown("Top keywords per cluster (approximate):")
                    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
                    terms = vectorizer.get_feature_names_out()
                    for i in range(kmeans.cluster_centers_.shape[0]):
                        top_terms = [terms[ind] for ind in order_centroids[i, :8] if ind < len(terms)]
                        st.write(f"Cluster {i}: " + ", ".join(top_terms))
            except Exception as e:
                st.write("Clustering not available for this vendor (error or insufficient text).")
                st.write(str(e))

    else:
        # Overview aggregated view
        with right_col:
            st.header("Overview — aggregated view")
            top_v = df.groupby('Vendor Name').agg({'Vendor Sales':'sum','Serial Number':'count'}).rename(columns={'Serial Number':'Listings'}).reset_index()
            top_v = top_v.sort_values('Vendor Sales', ascending=False).head(20)
            st.subheader("Top vendors by Vendor Sales (top 20)")
            st.dataframe(top_v)

            # Product type distribution (keyword-based) — FIXED
            st.subheader("Product type distribution (keyword-based)")
            keywords = ['ketamine','cocaine','mdma','heroin','meth','lsd','weed','hash','2cb','mephedrone']
            def classify_keyword(s):
                s = str(s).lower()
                for k in keywords:
                    if k in s:
                        return k
                return 'other'

            df['type_keyword'] = (df['Product Name'].fillna("") + ' ' + df['Description'].fillna('')).apply(classify_keyword)
            # Use Series.value_counts() then create DataFrame properly
            type_counts = df['type_keyword'].value_counts()
            dist = pd.DataFrame({'type': type_counts.index, 'count': type_counts.values})
            # Plot pie
            if dist.shape[0] > 0:
                fig_k = px.pie(dist, names='type', values='count', title='Estimated product types')
                st.plotly_chart(fig_k, use_container_width=True)
            else:
                st.info("No product types found.")

            # Countries detected summary — safe rename
            st.subheader("Countries detected in dataset")
            country_counts = df['Detected Country'].value_counts()
            country_summary = pd.DataFrame({'Detected Country': country_counts.index, 'count': country_counts.values})
            st.dataframe(country_summary)

            # OPTIONAL: global clustering on all products (safe — only if enough data)
            st.subheader("Global ML clustering (overview)")
            combined_texts = (df['Product Name'].fillna("") + "\n" + df['Description'].fillna("")).astype(str).tolist()
            try:
                nonempty_all = sum(1 for t in combined_texts if t.strip())
                if nonempty_all < 10:
                    st.info("Not enough product descriptions across dataset for global clustering (need ~10+).")
                else:
                    k_global = st.slider("Choose number of clusters (global)", min_value=2, max_value=12, value=6, key='k_global_slider')
                    labels_all, vec_all, kmeans_all = cluster_descriptions_for_texts(combined_texts, n_clusters=k_global)
                    df['global_cluster'] = labels_all
                    cluster_counts_all = df['global_cluster'].value_counts().sort_index()
                    cluster_df_all = pd.DataFrame({'cluster': cluster_counts_all.index, 'count': cluster_counts_all.values})
                    fig_global = px.bar(cluster_df_all, x='cluster', y='count', title='Global cluster counts')
                    st.plotly_chart(fig_global, use_container_width=True)
            except Exception as e:
                st.write("Global clustering skipped or failed.")
                st.write(str(e))

            st.markdown("\n\nUse the left filters to choose a country or search for vendors/products. Click a vendor to see details and ML analysis.")

    # Footer / dataset download
    st.markdown("---")
    st.write("Dataset preview")
    st.dataframe(df.head(200))

    csv = filtered.to_csv(index=False)
    st.download_button(label="Download filtered data (CSV)", data=csv, file_name='filtered_darknet_data.csv', mime='text/csv')

else:
    st.info("Upload your dataset to begin. Use the sample JSON structure (list of objects) you provided earlier.")

# README block (kept for convenience)
README = '''
Project: Darknet Marketplace Dashboard (Streamlit)

Requirements (create a virtual env and install):
pip install streamlit pandas numpy scikit-learn plotly pycountry

Run:
streamlit run vendor.py

Notes:
- Dataset format: JSON array with objects as shown in your sample. CSV also supported.
- If you do not have a 'Detected Country' column, the app will try to detect country names inside Description / Sales Policy / URL.
- ML clustering is basic: TF-IDF (descriptions) + KMeans. You can tweak number of clusters and the global cluster slider.
'''