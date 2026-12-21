from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().with_name("CarPrice_Assignment.csv")
BINARY_MAPPINGS = {
    "fueltype": {"gas": 0, "diesel": 1},
    "aspiration": {"std": 0, "turbo": 1},
    "doornumber": {"two": 0, "four": 1},
    "enginelocation": {"front": 0, "rear": 1},
}
BRAND_ALIASES = {
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
}


def normalize_brands(values: pd.Series) -> pd.Series:
    return values.str.split().str[0].str.lower().replace(BRAND_ALIASES)


def load_training_data():
    df = pd.read_csv(DATA_PATH).drop(columns=["car_ID"])
    df["Brand"] = normalize_brands(df["CarName"])
    df = df.drop(columns=["CarName"])

    for column, mapping in BINARY_MAPPINGS.items():
        df[column] = df[column].map(mapping)

    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()
    rare_values = {}
    rank_maps = {}
    dropdown_options = {}

    for column in categorical_columns:
        proportions = df[column].value_counts(normalize=True, dropna=False)
        rare = proportions[proportions <= 0.02].index
        rare_values[column] = set(rare)
        df[column] = df[column].where(~df[column].isin(rare), "others")

        average_prices = df.groupby(column)["price"].mean()
        ranks = average_prices.rank(method="dense", ascending=False).astype(int)
        rank_maps[column] = ranks.to_dict()
        dropdown_options[column] = sorted(df[column].dropna().unique().tolist())
        df[f"{column}_rank"] = df[column].map(ranks)

    df = df.drop(columns=categorical_columns)
    X = df.drop(columns=["price"])
    y = df["price"]
    metadata = {
        "categorical_columns": categorical_columns,
        "rare_values": rare_values,
        "rank_maps": rank_maps,
        "dropdown_options": dropdown_options,
        "feature_columns": X.columns.tolist(),
    }
    return X, y, metadata


@st.cache_resource
def train_price_model():
    X, y, metadata = load_training_data()
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    model = RFE(estimator=LinearRegression(), n_features_to_select=10)
    model.fit(X_scaled, y)
    return scaler, model, metadata, X


def make_model_row(form_values, metadata):
    row = pd.DataFrame([form_values])
    for column, mapping in BINARY_MAPPINGS.items():
        row[column] = row[column].map(mapping)

    for column in metadata["categorical_columns"]:
        rare = metadata["rare_values"][column]
        row[column] = row[column].where(~row[column].isin(rare), "others")
        row[f"{column}_rank"] = row[column].map(metadata["rank_maps"][column])

    row = row.drop(columns=metadata["categorical_columns"])
    return row.reindex(columns=metadata["feature_columns"])


st.set_page_config(page_title="Car Price Estimator", page_icon="🚘", layout="wide")
st.title("Car Price Estimator")
st.write("Enter the car’s specifications to get an estimated price from the trained model.")

try:
    scaler, model, metadata, X = train_price_model()
except Exception as error:
    st.error(f"Could not load the car data or train the model: {error}")
    st.stop()

with st.form("car_details"):
    st.subheader("Car details")
    values = {}
    numeric_columns = [
        column
        for column in X.columns
        if not column.endswith("_rank") and column not in BINARY_MAPPINGS
    ]

    left, right = st.columns(2)
    for index, column in enumerate(numeric_columns):
        target = left if index % 2 == 0 else right
        series = X[column]
        minimum = float(series.min())
        maximum = float(series.max())
        default = float(series.median())
        integer_column = pd.api.types.is_integer_dtype(series)
        step = 1.0 if integer_column else max((maximum - minimum) / 100, 0.01)
        entered_value = target.number_input(
            column.replace("_", " ").title(),
            min_value=minimum,
            max_value=maximum,
            value=default,
            step=step,
        )
        values[column] = int(entered_value) if integer_column else entered_value

    st.subheader("Choose categories")
    binary_labels = {
        "fueltype": {"Gas": "gas", "Diesel": "diesel"},
        "aspiration": {"Standard": "std", "Turbo": "turbo"},
        "doornumber": {"Two": "two", "Four": "four"},
        "enginelocation": {"Front": "front", "Rear": "rear"},
    }
    binary_columns = st.columns(4)
    for index, (column, labels) in enumerate(binary_labels.items()):
        label = binary_columns[index].selectbox(column.title(), list(labels))
        values[column] = labels[label]

    categorical_columns = metadata["categorical_columns"]
    category_widgets = st.columns(3)
    for index, column in enumerate(categorical_columns):
        options = metadata["dropdown_options"][column]
        selected = category_widgets[index % 3].selectbox(
            column.title(), options, format_func=lambda value: str(value).title()
        )
        values[column] = selected

    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    model_row = make_model_row(values, metadata)
    scaled_row = pd.DataFrame(
        scaler.transform(model_row), columns=model_row.columns
    )
    predicted_price = float(model.predict(scaled_row)[0])
    st.success(f"Estimated car price: ${predicted_price:,.2f}")

with st.expander("Model information"):
    st.write("The estimator uses linear regression with recursive feature elimination (RFE), selecting 10 features.")
    st.write("Selected model features:")
    st.write(X.columns[model.support_].tolist())
