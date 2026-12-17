
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# Page configuration
st.set_page_config(
    page_title="Hotel Booking Prediction",
    layout="wide"
)

st.title("HOTEL BOOKING CANCELLATION PREDICTION")
st.subheader("Machine Learning Web Application")

st.write(
    "Predict whether a hotel booking will be "
    "Canceled or Not Canceled."
)

st.divider()


# Dataset and model training
@st.cache_resource
def train_model():

    df = pd.read_csv("hotel_booking.csv")

    # Features available in the actual dataset
    features = [
        "hotel",
        "lead_time",
        "arrival_date_year",
        "arrival_date_month",
        "arrival_date_week_number",
        "arrival_date_day_of_month",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "babies",
        "meal",
        "country",
        "market_segment",
        "distribution_channel",
        "is_repeated_guest",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "reserved_room_type",
        "booking_changes",
        "deposit_type",
        "days_in_waiting_list",
        "customer_type",
        "adr",
        "required_car_parking_spaces",
        "total_of_special_requests"
    ]

    X = df[features].copy()

    # Target variable
    y = df["is_canceled"].astype(int)

    # Separate numerical and categorical columns
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numeric_process = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical preprocessing
    categorical_process = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Column transformer
    preprocessor = ColumnTransformer([
        ("num", numeric_process, numeric_features),
        ("cat", categorical_process, categorical_features)
    ])

    # Train and test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Random Forest model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Model evaluation
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return (
        df,
        model,
        accuracy,
        features,
        numeric_features,
        categorical_features
    )


# Load and train model
try:
    with st.spinner("Loading dataset and training model..."):

        (
            df,
            model,
            accuracy,
            features,
            numeric_features,
            categorical_features
        ) = train_model()

    st.success("Dataset Loaded Successfully!")

except Exception as e:
    st.error(f"Error loading dataset or training model: {e}")
    st.stop()


# Dataset information
st.header("Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Features", len(df.columns))
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()


# Booking input section
st.header("Enter Hotel Booking Details")

integer_features = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests"
]


with st.form("booking_form"):

    user_data = {}

    st.subheader("Booking Information")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        with (col1 if i % 2 == 0 else col2):

            label = feature.replace("_", " ").title()

            if feature in categorical_features:

                values = sorted(
                    df[feature].dropna().unique().tolist()
                )

                user_data[feature] = st.selectbox(
                    label,
                    values
                )

            else:

                minimum = float(df[feature].min())
                maximum = float(df[feature].max())
                default = float(df[feature].median())

                if feature in integer_features:

                    user_data[feature] = st.number_input(
                        label,
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=int(round(default)),
                        step=1
                    )

                else:

                    user_data[feature] = st.number_input(
                        label,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=0.1,
                        format="%.2f"
                    )

    submit = st.form_submit_button(
        "Predict Booking Status",
        use_container_width=True
    )


# Prediction
if submit:

    new_booking = pd.DataFrame([user_data])

    # Convert numerical columns
    for feature in integer_features:
        if feature in new_booking.columns:
            new_booking[feature] = new_booking[feature].astype(int)

    prediction = model.predict(new_booking)[0]

    probability = model.predict_proba(new_booking)[0]

    canceled_probability = probability[
        list(model.classes_).index(1)
    ] * 100

    not_canceled_probability = probability[
        list(model.classes_).index(0)
    ] * 100

    st.divider()

    st.header("Prediction Result")

    if prediction == 1:

        st.error("Booking Status: CANCELED")

    else:

        st.success("Booking Status: NOT CANCELED")

    col1, col2 = st.columns(2)

    col1.metric(
        "Cancellation Probability",
        f"{canceled_probability:.2f}%"
    )

    col2.metric(
        "Not Canceled Probability",
        f"{not_canceled_probability:.2f}%"
    )

    st.subheader("Prediction Probability")

    st.write("Canceled")
    st.progress(int(round(canceled_probability)))

    st.write("Not Canceled")
    st.progress(int(round(not_canceled_probability)))


# Footer
st.divider()

st.write(
    "This application predicts hotel booking cancellation "
    "using a Random Forest Classification algorithm."
)
