import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os

from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler

st.set_page_config(layout="wide", page_title="India Housing Explorer")

st.title("India Housing — Preprocessing & EDA")
st.markdown("Upload your `india_housing_prices.csv` (or a CSV with the same columns). The app will preprocess & show EDA.")

# -----------------------
# File upload / load
# -----------------------
uploaded = st.file_uploader("Upload CSV file", type=["csv"])
use_local_if_exists = st.checkbox("Auto-load Dataset/india_housing_prices.csv if present", value=True)

if uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read uploaded CSV: {e}")
        st.stop()
elif use_local_if_exists and os.path.exists("Dataset/india_housing_prices.csv"):
    df_raw = pd.read_csv("Dataset/india_housing_prices.csv")
    st.info("Loaded Dataset/india_housing_prices.csv from disk")
else:
    st.info("Please upload a CSV file or enable auto-load. You can also use the example button below.")
    if st.button("Use small example dataset"):
        rng = np.random.default_rng(42)
        df_raw = pd.DataFrame({
            "ID": np.arange(1,501),
            "Price_in_Lakhs": rng.integers(20,2000,500),
            "Price_per_SqFt": rng.uniform(2000,15000,500),
            "Size_in_SqFt": rng.integers(300,4000,500),
            "State": np.random.choice(["StateA","StateB","StateC"],500),
            "City": np.random.choice(["CityX","CityY","CityZ"],500),
            "Locality": np.random.choice(["Loc1","Loc2","Loc3","Loc4"],500),
            "BHK": np.random.choice([1,2,3,4],500),
            "Nearby_Schools": rng.integers(0,10,500),
            "Nearby_Hospitals": rng.integers(0,5,500),
            "Public_Transport_Accessibility": rng.integers(0,3,500),
            "Furnished_Status": np.random.choice(["Furnished","Semi-Furnished","Unfurnished"],500),
            "Facing": np.random.choice(["North","South","East","West"],500),
            "Owner_Type": np.random.choice(["Owner","Builder","Agent"],500),
            "Availability_Status": np.random.choice(["Ready","Under Construction","Sold Out"],500),
            "Parking_Space": np.random.choice(["None","Open","Covered"],500),
            "Age_of_Property": rng.integers(0,40,500),
            "Amenities": np.random.choice(["Gym, Pool","Park, Gym","Clubhouse","Pool, Gym, Park","Gym"],500)
        })
    else:
        st.stop()

# Show basic info
st.subheader("Raw data preview")
st.write("Rows:", df_raw.shape[0], "Columns:", df_raw.shape[1])
st.dataframe(df_raw.head(10))

# -----------------------
# Preprocessing 
# -----------------------
st.subheader("Preprocessing")

# Drop ID if present
df = df_raw.copy()
if "ID" in df.columns:
    df = df.drop(columns=["ID"])
    st.write("Dropped column: ID")

# Separate numeric & categorical
num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
st.write("Numeric columns detected:", num_cols)
st.write("Categorical columns detected:", categorical_cols)

# Identify non-encoded columns (your original set)
non_encoded_cols_default = ['Amenities', 'State', 'City', 'Locality']
non_encoded_cols = [c for c in non_encoded_cols_default if c in df.columns]

# Label encoding for categorical columns except non_encoded_cols
categorical_to_encode = [c for c in categorical_cols if c not in non_encoded_cols]
st.write("Will label-encode:", categorical_to_encode)

df_encoded = df.copy()
le = LabelEncoder()
for col in categorical_to_encode:
    try:
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    except Exception as e:
        st.warning(f"Could not label-encode column {col}: {e}")

# Amenities: MultiLabelBinarizer (if present)
if 'Amenities' in df_encoded.columns:
    st.write("Encoding Amenities with MultiLabelBinarizer")
    # ensure string and handle NaN
    df_encoded['Amenities_List'] = df_encoded['Amenities'].fillna("").astype(str).apply(lambda x: [s.strip() for s in x.split(',') if s.strip()])
    mlb = MultiLabelBinarizer()
    try:
        amenities_encoded = pd.DataFrame(mlb.fit_transform(df_encoded['Amenities_List']),
                                         columns=mlb.classes_,
                                         index=df_encoded.index)
        amenities_encoded = amenities_encoded.add_prefix("Amenity_")
        df_encoded = pd.concat([df_encoded, amenities_encoded], axis=1)
        df_encoded = df_encoded.drop(columns=['Amenities', 'Amenities_List'])
    except Exception as e:
        st.warning(f"Failed to MultiLabelBinarize Amenities: {e}")
else:
    st.write("No Amenities column found; skipping amenity encoding.")

# Scaling numerical features
st.write("Scaling numerical features using StandardScaler (create new df_scaled).")
df_scaled = df_encoded.copy()
num_cols_present = [c for c in num_cols if c in df_scaled.columns]
if len(num_cols_present) > 0:
    scaler = StandardScaler()
    df_scaled[num_cols_present] = scaler.fit_transform(df_scaled[num_cols_present])
else:
    st.warning("No numeric columns found to scale.")

# Feature engineering (School_Density_Score, Infrastructure_Score)
if ('Nearby_Schools' in df_scaled.columns) and ('Size_in_SqFt' in df_scaled.columns):
    df_scaled['School_Density_Score'] = df_scaled['Nearby_Schools'] / (df_scaled['Size_in_SqFt'].replace(0, np.nan))
    # scale this new score
    df_scaled['School_Density_Score'] = scaler.fit_transform(df_scaled[['School_Density_Score']].fillna(0))
else:
    st.info("Skipping School_Density_Score - missing Nearby_Schools or Size_in_SqFt")

# Infrastructure score: sum of available columns
infra_components = []
for c in ['Nearby_Schools', 'Nearby_Hospitals', 'Public_Transport_Accessibility']:
    if c in df_scaled.columns:
        infra_components.append(df_scaled[c])
if infra_components:
    df_scaled['Infrastructure_Score'] = np.sum(infra_components, axis=0)
else:
    # create a default zero column if none present
    df_scaled['Infrastructure_Score'] = 0

# Good Investment label (safe checks)
if 'Price_per_SqFt' in df_scaled.columns and 'Infrastructure_Score' in df_scaled.columns and 'Age_of_Property' in df.columns:
    price_threshold = df_scaled['Price_per_SqFt'].median()
    infra_threshold = df_scaled['Infrastructure_Score'].median()
    df_scaled['Good_Investment'] = (
        (df_scaled['Price_per_SqFt'] < price_threshold) &
        (df_scaled['Infrastructure_Score'] > infra_threshold) &
        (df['Age_of_Property'] < 25)
    ).astype(int)
    st.write("Created Good_Investment label using thresholds.")
else:
    st.info("Skipping Good_Investment label (missing Price_per_SqFt, Infrastructure_Score, or Age_of_Property)")

# Show processed preview
st.write("Processed dataframe preview:")
st.dataframe(df_scaled.head(10))

# Allow user to download processed CSV
csv_buf = io.StringIO()
df_scaled.to_csv(csv_buf, index=False)
st.download_button("Download processed CSV", csv_buf.getvalue(), file_name="processed_realestate.csv", mime="text/csv")

# -----------------------
# Exploratory Data Analysis (plots)
# -----------------------
st.subheader("Exploratory Data Analysis (plots)")

sns.set_style("whitegrid")

# Distribution of Property Prices (original Price_in_Lakhs if present)
if 'Price_in_Lakhs' in df.columns:
    fig, ax = plt.subplots(figsize=(10,3))
    sns.histplot(df['Price_in_Lakhs'].dropna(), kde=True, ax=ax)
    ax.set_title("Distribution of Property Prices (Price_in_Lakhs)")
    st.pyplot(fig)
else:
    st.info("Column Price_in_Lakhs not found - skipping price distribution plot.")

# Distribution of Property Sizes
if 'Size_in_SqFt' in df.columns:
    fig, ax = plt.subplots(figsize=(10,3))
    sns.histplot(df['Size_in_SqFt'].dropna(), kde=True, ax=ax)
    ax.set_title("Distribution of Property Sizes (Size_in_SqFt)")
    st.pyplot(fig)

# Average Property Price by State
if 'State' in df.columns and 'Price_in_Lakhs' in df.columns:
    df_state = df.groupby('State', dropna=True)['Price_in_Lakhs'].mean().reset_index().sort_values(by='Price_in_Lakhs', ascending=False)
    fig, ax = plt.subplots(figsize=(12,3))
    sns.barplot(x='State', y='Price_in_Lakhs', data=df_state, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
    ax.set_title("Average Property Price by State")
    st.pyplot(fig)

# Average Property Price by City
if 'City' in df.columns and 'Price_in_Lakhs' in df.columns:
    df_city = df.groupby('City', dropna=True)['Price_in_Lakhs'].mean().reset_index().sort_values(by='Price_in_Lakhs', ascending=False)
    fig, ax = plt.subplots(figsize=(12,3))
    sns.barplot(x='City', y='Price_in_Lakhs', data=df_city, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
    ax.set_title("Average Property Price by City")
    st.pyplot(fig)

# Median Age of Properties by Locality (show as table)
if 'Locality' in df.columns and 'Age_of_Property' in df.columns:
    df_locality_age = df.groupby("Locality")["Age_of_Property"].median().sort_values()
    st.write("Median Age of Properties by Locality (top 20):")
    st.write(df_locality_age.head(20))

# BHK Distribution across Cities
if 'City' in df.columns and 'BHK' in df.columns:
    fig, ax = plt.subplots(figsize=(12,4))
    sns.countplot(x='City', hue='BHK', data=df, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
    ax.set_title("BHK Distribution Across Cities")
    st.pyplot(fig)

# Price trends for top 5 most expensive localities
if 'Locality' in df.columns and 'Price_in_Lakhs' in df.columns:
    top_localities = df.groupby("Locality")["Price_in_Lakhs"].mean().nlargest(5).index
    df_top = df[df["Locality"].isin(top_localities)]
    fig, ax = plt.subplots(figsize=(10,3))
    sns.lineplot(x="Locality", y="Price_in_Lakhs", data=df_top, estimator="mean", ax=ax)
    ax.set_title("Price Trends – Top 5 Expensive Localities")
    st.pyplot(fig)

# Correlation heatmap among numeric features
if len(num_cols_present) >= 2:
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(df[num_cols_present].corr(), annot=True, cmap='coolwarm', ax=ax)
    ax.set_title("Correlation heatmap (original numeric columns)")
    st.pyplot(fig)

# Nearby Schools vs Price per SqFt (bar)
if 'Nearby_Schools' in df.columns and 'Price_per_SqFt' in df.columns:
    fig, ax = plt.subplots(figsize=(8,3))
    sns.barplot(x="Nearby_Schools", y="Price_per_SqFt", data=df, ax=ax)
    ax.set_title("Nearby Schools vs Price per SqFt")
    st.pyplot(fig)

# Nearby Hospitals vs Price per SqFt (bar)
if 'Nearby_Hospitals' in df.columns and 'Price_per_SqFt' in df.columns:
    fig, ax = plt.subplots(figsize=(8,3))
    sns.barplot(x="Nearby_Hospitals", y="Price_per_SqFt", data=df, ax=ax)
    ax.set_title("Nearby Hospitals vs Price per SqFt")
    st.pyplot(fig)

# Price vs Furnished Status
if 'Furnished_Status' in df.columns and 'Price_in_Lakhs' in df.columns:
    fig, ax = plt.subplots(figsize=(8,3))
    sns.boxplot(x="Furnished_Status", y="Price_in_Lakhs", data=df, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_title("Price Variation by Furnished Status")
    st.pyplot(fig)

# Facing vs Price per SqFt
if 'Facing' in df.columns and 'Price_per_SqFt' in df.columns:
    fig, ax = plt.subplots(figsize=(8,3))
    sns.barplot(x="Facing", y="Price_per_SqFt", data=df, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_title("Price per SqFt by Direction Facing")
    st.pyplot(fig)

# Owner type count
if 'Owner_Type' in df.columns:
    fig, ax = plt.subplots(figsize=(6,3))
    sns.countplot(x="Owner_Type", data=df, ax=ax)
    ax.set_title("Owner_Type Distribution")
    st.pyplot(fig)

# Availability status count
if 'Availability_Status' in df.columns:
    fig, ax = plt.subplots(figsize=(6,3))
    sns.countplot(x="Availability_Status", data=df, ax=ax)
    ax.set_title("Availability Distribution")
    st.pyplot(fig)

# Parking space vs price
if 'Parking_Space' in df.columns and 'Price_in_Lakhs' in df.columns:
    fig, ax = plt.subplots(figsize=(6,3))
    sns.boxplot(x="Parking_Space", y="Price_in_Lakhs", data=df, ax=ax)
    ax.set_title("Parking Space vs Price")
    st.pyplot(fig)

# Amenities influence (Amenity_Count)
if 'Amenities' in df.columns and 'Price_per_SqFt' in df.columns:
    df['Amenity_Count'] = df['Amenities'].fillna("").astype(str).apply(lambda x: len([s for s in x.split(',') if s.strip()]))
    fig, ax = plt.subplots(figsize=(8,3))
    sns.barplot(x="Amenity_Count", y="Price_per_SqFt", data=df, ax=ax)
    ax.set_title("Amenities Count vs Price_per_SqFt")
    st.pyplot(fig)

# Transport Accessibility impact
if 'Public_Transport_Accessibility' in df.columns and 'Price_per_SqFt' in df.columns:
    fig, ax = plt.subplots(figsize=(8,3))
    sns.barplot(x="Public_Transport_Accessibility", y="Price_per_SqFt", data=df, ax=ax)
    ax.set_title("Transport Accessibility vs Price_per_SqFt")
    st.pyplot(fig)

st.info("EDA complete. Scroll up to view charts. Use the Download button to get the processed CSV.")
