

import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = "Train_data.csv"

FEATURE_COLUMNS = [
    "Total_Stops", "Journey_day", "Journey_month", "Dep_hour", "Dep_min",
    "Arrival_hour", "Arrival_min", "Duration_hours", "Duration_mins",
    "Airline_Air India", "Airline_GoAir", "Airline_IndiGo",
    "Airline_Jet Airways", "Airline_Jet Airways Business",
    "Airline_Multiple carriers", "Airline_Multiple carriers Premium economy",
    "Airline_SpiceJet", "Airline_Trujet", "Airline_Vistara",
    "Airline_Vistara Premium economy",
    "Source_Chennai", "Source_Delhi", "Source_Kolkata", "Source_Mumbai",
    "Destination_Cochin", "Destination_Delhi", "Destination_Hyderabad",
    "Destination_Kolkata", "Destination_New Delhi",
]

AIRLINES = [
    "Air Asia", "Air India", "GoAir", "IndiGo", "Jet Airways",
    "Jet Airways Business", "Multiple carriers",
    "Multiple carriers Premium economy", "SpiceJet", "Trujet",
    "Vistara", "Vistara Premium economy",
]
SOURCES = ["Banglore", "Chennai", "Delhi", "Kolkata", "Mumbai"]
DESTINATIONS = ["Banglore", "Cochin", "Delhi", "Hyderabad", "Kolkata", "New Delhi"]
STOPS = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}

BEST_PARAMS = dict(
    n_estimators=700,
    max_depth=20,
    min_samples_split=15,
    min_samples_leaf=1,
    max_features=1.0,  # equivalent to old max_features="auto" for a regressor
    random_state=42,
    n_jobs=-1,
)


# ----------------------------------------------------------------------
# Training pipeline (same steps as flight-fare-prediction.ipynb)
# ----------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.dropna(inplace=True)

    df["Journey_day"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y").dt.day
    df["Journey_month"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y").dt.month
    df.drop(["Date_of_Journey"], axis=1, inplace=True)

    dep_parsed = pd.to_datetime(df["Dep_Time"], format="%H:%M")
    df["Dep_hour"] = dep_parsed.dt.hour
    df["Dep_min"] = dep_parsed.dt.minute
    df.drop(["Dep_Time"], axis=1, inplace=True)

    arr_parsed = pd.to_datetime(df["Arrival_Time"], format="mixed")
    df["Arrival_hour"] = arr_parsed.dt.hour
    df["Arrival_min"] = arr_parsed.dt.minute
    df.drop(["Arrival_Time"], axis=1, inplace=True)

    duration = list(df["Duration"])
    for i in range(len(duration)):
        if len(duration[i].split()) != 2:
            if "h" in duration[i]:
                duration[i] = duration[i].strip() + " 0m"
            else:
                duration[i] = "0h " + duration[i]
    duration_hours, duration_mins = [], []
    for i in range(len(duration)):
        duration_hours.append(int(duration[i].split(sep="h")[0]))
        duration_mins.append(int(duration[i].split(sep="m")[0].split()[-1]))
    df["Duration_hours"] = duration_hours
    df["Duration_mins"] = duration_mins
    df.drop(["Duration"], axis=1, inplace=True)

    airline = pd.get_dummies(df["Airline"], prefix="Airline", drop_first=True)
    source = pd.get_dummies(df["Source"], prefix="Source", drop_first=True)
    destination = pd.get_dummies(df["Destination"], prefix="Destination", drop_first=True)

    df.drop(["Route", "Additional_Info"], axis=1, inplace=True, errors="ignore")
    df.replace(
        {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4},
        inplace=True,
    )

    data = pd.concat([df, airline, source, destination], axis=1)
    data.drop(["Airline", "Source", "Destination"], axis=1, inplace=True)

    for col in FEATURE_COLUMNS:
        if col not in data.columns:
            data[col] = 0

    return data


@st.cache_resource(show_spinner="Training model on Train_data.csv (only happens once)...")
def train_model(csv_bytes: bytes):
    from io import BytesIO
    train_data = pd.read_csv(BytesIO(csv_bytes))
    data = build_features(train_data)

    X = data[FEATURE_COLUMNS]
    y = data["Price"]

    model = RandomForestRegressor(**BEST_PARAMS)
    model.fit(X, y)
    return model


def build_feature_row(airline, source, destination, stops,
                       journey_date, dep_time, arr_time):
    row = {col: 0 for col in FEATURE_COLUMNS}

    row["Total_Stops"] = STOPS[stops]
    row["Journey_day"] = journey_date.day
    row["Journey_month"] = journey_date.month
    row["Dep_hour"] = dep_time.hour
    row["Dep_min"] = dep_time.minute
    row["Arrival_hour"] = arr_time.hour
    row["Arrival_min"] = arr_time.minute

    dep_dt = dt.datetime.combine(dt.date.today(), dep_time)
    arr_dt = dt.datetime.combine(dt.date.today(), arr_time)
    if arr_dt <= dep_dt:
        arr_dt += dt.timedelta(days=1)
    duration = arr_dt - dep_dt
    row["Duration_hours"] = duration.seconds // 3600
    row["Duration_mins"] = (duration.seconds % 3600) // 60

    airline_col = f"Airline_{airline}"
    if airline_col in row:
        row[airline_col] = 1

    source_col = f"Source_{source}"
    if source_col in row:
        row[source_col] = 1

    dest_col = f"Destination_{destination}"
    if dest_col in row:
        row[dest_col] = 1

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


# ----------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Flight Fare Predictor", page_icon="✈️", layout="centered")
st.title("✈️ Flight Fare Prediction")
st.write("Enter your flight details and get an estimated ticket price from a Random Forest model trained on the flight fare dataset.")

# Load the training data — from disk if present, otherwise ask for an upload
csv_bytes = None
try:
    with open(DATA_PATH, "rb") as f:
        csv_bytes = f.read()
except FileNotFoundError:
    st.warning(f"`{DATA_PATH}` not found next to app.py.")
    uploaded = st.file_uploader("Upload Train_data.csv to continue", type="csv")
    if uploaded is not None:
        csv_bytes = uploaded.read()

if csv_bytes is None:
    st.stop()

model = train_model(csv_bytes)

col1, col2 = st.columns(2)
with col1:
    airline = st.selectbox("Airline", AIRLINES)
    source = st.selectbox("Source", SOURCES)
    destination = st.selectbox("Destination", DESTINATIONS)
    stops = st.selectbox("Total Stops", list(STOPS.keys()))

with col2:
    journey_date = st.date_input("Date of Journey", dt.date.today())
    dep_time = st.time_input("Departure Time", dt.time(9, 0))
    arr_time = st.time_input("Arrival Time", dt.time(12, 0))

if source == destination:
    st.warning("Source and Destination should be different.")

if st.button("Predict Fare", type="primary"):
    features = build_feature_row(airline, source, destination, stops,
                                  journey_date, dep_time, arr_time)
    prediction = model.predict(features)[0]

    st.metric("Predicted Fare", f"₹{prediction:,.0f}")

    duration_h = features["Duration_hours"].iloc[0]
    duration_m = features["Duration_mins"].iloc[0]
    st.caption(f"Estimated flight duration: {duration_h}h {duration_m}m")

    if prediction < 5000:
        st.success("Budget-friendly fare 🟢")
    elif prediction < 10000:
        st.info("Mid-range fare 🟡")
    else:
        st.warning("Premium fare 🔴")
