import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌍", layout="wide")

APP_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(APP_DIR, "data")

@st.cache_data
def load_data():
    filenames = {
        "users": "User.xlsx",
        "transactions": "Transaction.xlsx",
        "types": "Type.xlsx",
        "modes": "Mode.xlsx",
        "regions": "Region.xlsx",
        "countries": "Country.xlsx",
        "continents": "Continent.xlsx",
        "cities": "City.xlsx",
        "items": "Item.xlsx",
    }
    # Support both layouts: Excel files inside ./data/ OR beside app.py.
    data_folder_complete = all(os.path.exists(os.path.join(DATA_DIR, f)) for f in filenames.values())
    root_folder_complete = all(os.path.exists(os.path.join(APP_DIR, f)) for f in filenames.values())
    if data_folder_complete:
        source_dir = DATA_DIR
    elif root_folder_complete:
        source_dir = APP_DIR
    else:
        missing_data = [f for f in filenames.values() if not os.path.exists(os.path.join(DATA_DIR, f))]
        missing_root = [f for f in filenames.values() if not os.path.exists(os.path.join(APP_DIR, f))]
        raise FileNotFoundError(
            "Some Excel files are missing. Keep all nine files either in a 'data' folder "
            "beside app.py or directly beside app.py. "
            f"Missing from data/: {', '.join(missing_data)}. "
            f"Missing from repository root: {', '.join(missing_root)}."
        )
    data = {}
    for key, filename in filenames.items():
        path = os.path.join(source_dir, filename)
        data[key] = pd.read_excel(path)
    return data

def values(df, column):
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())

@st.cache_data
def prepare_master():
    d = load_data()
    tx = d["transactions"].copy()
    users = d["users"].drop_duplicates("UserId")
    items = d["items"].drop_duplicates("AttractionId")

    master = tx.merge(users, on="UserId", how="left")
    master = master.merge(items, on="AttractionId", how="left")
    master = master.merge(d["modes"], left_on="VisitMode", right_on="VisitModeId", how="left")
    master = master.merge(d["types"], on="AttractionTypeId", how="left")
    master = master.merge(d["continents"], on="ContinentId", how="left")
    master = master.merge(d["regions"], on="RegionId", how="left", suffixes=("", "_region"))
    master = master.merge(d["countries"], on="CountryId", how="left", suffixes=("", "_country"))
    master = master.merge(d["cities"], on="CityId", how="left", suffixes=("", "_city"))

    # Standardize feature names used by the app.
    master["ContinentName"] = master["Continent"]
    master["RegionName"] = master["Region"]
    master["CountryName"] = master["Country"]
    master["VisitModeName"] = master["VisitMode_y"] if "VisitMode_y" in master.columns else master["VisitMode"]
    master["AttractionTypeName"] = master["AttractionType"]
    master["AttractionName"] = master["Attraction"].fillna("Unknown attraction")
    for col in ["Rating", "VisitYear", "VisitMonth"]:
        master[col] = pd.to_numeric(master[col], errors="coerce")
    master = master.dropna(subset=["Rating", "UserId", "AttractionId"])
    return master, d

def model_pipeline(features, estimator):
    categorical = [c for c in features if c not in ("VisitYear", "VisitMonth")]
    numerical = [c for c in features if c in ("VisitYear", "VisitMonth")]
    transformers = []
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    if numerical:
        transformers.append(("numerical", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numerical))
    return Pipeline([
        ("preprocessor", ColumnTransformer(transformers)),
        ("model", estimator)
    ])

@st.cache_resource
def train_models(_master):
    class_features = [
        "ContinentName", "RegionName", "CountryName",
        "VisitYear", "VisitMonth", "AttractionTypeName"
    ]
    reg_features = class_features + ["VisitModeName"]

    cls = _master.dropna(subset=["VisitModeName"]).copy()
    cls = cls[cls["VisitModeName"].astype(str).str.strip() != ""]
    reg = _master.dropna(subset=["Rating"]).copy()

    Xc, yc = cls[class_features], cls["VisitModeName"].astype(str)
    stratify = yc if yc.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42, stratify=stratify
    )
    classifier = model_pipeline(
        class_features,
        RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced")
    )
    classifier.fit(X_train, y_train)
    class_accuracy = accuracy_score(y_test, classifier.predict(X_test))

    Xr, yr = reg[reg_features], reg["Rating"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        Xr, yr, test_size=0.2, random_state=42
    )
    regressor = model_pipeline(
        reg_features,
        RandomForestRegressor(n_estimators=120, random_state=42)
    )
    regressor.fit(Xr_train, yr_train)
    predictions = regressor.predict(Xr_test)
    return (
        classifier, regressor, class_accuracy,
        mean_absolute_error(yr_test, predictions),
        r2_score(yr_test, predictions)
    )

try:
    master, data = prepare_master()
except Exception as error:
    st.error(f"Could not load the project datasets: {error}")
    st.stop()

st.sidebar.title("🌍 Tourism Analytics")
page = st.sidebar.radio(
    "Choose a section",
    ["Dashboard", "Visit Mode Prediction", "Rating Prediction",
     "Attraction Recommendations", "Data Explorer"]
)

st.title("🌍 Tourism Experience Analytics")
st.caption("Tourism trends, visitor behaviour prediction and attraction recommendations.")

if page == "Dashboard":
    st.header("Tourism Dashboard")
    a, b, c, dcol = st.columns(4)
    a.metric("Transactions", f"{len(data['transactions']):,}")
    b.metric("Unique users", f"{data['users']['UserId'].nunique():,}")
    c.metric("Attractions", f"{data['items']['AttractionId'].nunique():,}")
    dcol.metric("Average rating", f"{master['Rating'].mean():.2f} / 5")

    left, right = st.columns(2)
    mode_col = "VisitModeName"
    if mode_col in master.columns:
        mode_counts = master[mode_col].value_counts().rename_axis("Visit Mode").reset_index(name="Visits")
        left.plotly_chart(
            px.pie(mode_counts, names="Visit Mode", values="Visits", hole=0.4,
                   title="Visitor Mode Distribution"),
            use_container_width=True
        )
    monthly = master.groupby("VisitMonth").size().reset_index(name="Visits")
    right.plotly_chart(
        px.bar(monthly, x="VisitMonth", y="Visits", title="Visits by Month"),
        use_container_width=True
    )

    top = master.groupby("AttractionName").agg(
        Visits=("AttractionId", "count"), Average_Rating=("Rating", "mean")
    ).reset_index().nlargest(10, "Visits")
    st.plotly_chart(
        px.bar(top, x="Visits", y="AttractionName", orientation="h",
               title="Top 10 Most Visited Attractions", hover_data=["Average_Rating"]),
        use_container_width=True
    )

elif page == "Visit Mode Prediction":
    st.header("Visit Mode Prediction")
    st.write("Enter visitor and travel details to estimate the likely visit mode.")
    continents = values(data["continents"], "Continent")
    regions = values(data["regions"], "Region")
    countries = values(data["countries"], "Country")
    types = values(data["types"], "AttractionType")
    if not all([continents, regions, countries, types]):
        st.warning("Some required category values are missing from the datasets.")
        st.stop()

    with st.form("classification_form"):
        c1, c2, c3 = st.columns(3)
        continent = c1.selectbox("Continent", continents)
        region = c2.selectbox("Region", regions)
        country = c3.selectbox("Country", countries)
        year = c1.number_input("Visit Year", 2000, 2035, 2026)
        month = c2.selectbox("Visit Month", list(range(1, 13)))
        attraction_type = c3.selectbox("Attraction Type", types)
        submitted = st.form_submit_button("Predict Visit Mode", type="primary")

    if submitted:
        classifier, _, accuracy, _, _ = train_models(master)
        sample = pd.DataFrame([{
            "ContinentName": continent, "RegionName": region,
            "CountryName": country, "VisitYear": year,
            "VisitMonth": month, "AttractionTypeName": attraction_type
        }])
        probabilities = classifier.predict_proba(sample)[0]
        classes = classifier.named_steps["model"].classes_
        best = probabilities.argmax()
        st.success(f"Predicted Visit Mode: **{classes[best]}**")
        st.metric("Test accuracy", f"{accuracy:.1%}")
        chart = pd.DataFrame({"Visit Mode": classes, "Probability": probabilities})
        st.plotly_chart(px.bar(chart, x="Visit Mode", y="Probability",
                               title="Prediction Probabilities", range_y=[0, 1]),
                        use_container_width=True)

elif page == "Rating Prediction":
    st.header("Attraction Rating Prediction")
    continents = values(data["continents"], "Continent")
    regions = values(data["regions"], "Region")
    countries = values(data["countries"], "Country")
    types = values(data["types"], "AttractionType")
    modes = values(data["modes"], "VisitMode")
    with st.form("rating_form"):
        c1, c2, c3 = st.columns(3)
        continent = c1.selectbox("Continent", continents)
        region = c2.selectbox("Region", regions)
        country = c3.selectbox("Country", countries)
        year = c1.number_input("Visit Year", 2000, 2035, 2026)
        month = c2.selectbox("Visit Month", list(range(1, 13)))
        attraction_type = c3.selectbox("Attraction Type", types)
        visit_mode = st.selectbox("Visit Mode", modes)
        submitted = st.form_submit_button("Predict Rating", type="primary")

    if submitted:
        _, regressor, _, mae, r2 = train_models(master)
        sample = pd.DataFrame([{
            "ContinentName": continent, "RegionName": region,
            "CountryName": country, "VisitYear": year,
            "VisitMonth": month, "AttractionTypeName": attraction_type,
            "VisitModeName": visit_mode
        }])
        rating = float(regressor.predict(sample)[0])
        st.metric("Predicted Rating", f"{min(5, max(1, rating)):.2f} / 5")
        x, y = st.columns(2)
        x.metric("Test MAE", f"{mae:.3f}")
        y.metric("Test R²", f"{r2:.3f}")

elif page == "Attraction Recommendations":
    st.header("Attraction Recommendations")
    types = ["Any type"] + values(data["types"], "AttractionType")
    selected_type = st.selectbox("Preferred Attraction Type", types)
    min_rating = st.slider("Minimum average rating", 1.0, 5.0, 3.5, 0.5)

    recommendations = master.groupby("AttractionId").agg(
        Attraction=("AttractionName", "first"),
        Type=("AttractionTypeName", "first"),
        Average_Rating=("Rating", "mean"),
        Visits=("TransactionId", "count")
    ).reset_index()
    if selected_type != "Any type":
        recommendations = recommendations[recommendations["Type"] == selected_type]
    recommendations = recommendations[recommendations["Average_Rating"] >= min_rating]
    recommendations = recommendations.sort_values(
        ["Average_Rating", "Visits"], ascending=False
    ).head(20)

    st.dataframe(recommendations, use_container_width=True, hide_index=True)
    st.download_button(
        "Download recommendations CSV",
        recommendations.to_csv(index=False).encode("utf-8"),
        "tourism_recommendations.csv",
        "text/csv"
    )

else:
    st.header("Data Explorer")
    names = {
        "Transactions": "transactions", "Users": "users",
        "Attractions": "items", "Attraction Types": "types",
        "Visit Modes": "modes", "Cities": "cities",
        "Countries": "countries", "Regions": "regions",
        "Continents": "continents"
    }
    selected = st.selectbox("Choose a dataset", list(names))
    df = data[names[selected]]
    st.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
    st.dataframe(df.head(1000), use_container_width=True)
    st.download_button(
        "Download dataset as CSV",
        df.to_csv(index=False).encode("utf-8"),
        f"{names[selected]}.csv",
        "text/csv"
    )

st.divider()
st.caption("Tourism Experience Analytics | Academic project prototype")
