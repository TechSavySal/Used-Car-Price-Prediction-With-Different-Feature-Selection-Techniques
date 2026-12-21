import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import r2_score

csv_path = Path(__file__).resolve().with_name("CarPrice_Assignment.csv")
df = pd.read_csv(csv_path)
df = df.drop(columns=["car_ID"])
df["brand"] = df["CarName"].str.split().str[0].str.lower()
brand_aliases = {
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
}
df["brand"] = df["brand"].replace(brand_aliases)
df = df.drop(columns=["CarName"])

binary_mappings = {
    "fueltype": {"gas": 0, "diesel": 1},
    "aspiration": {"std": 0, "turbo": 1},
    "doornumber": {"two": 0, "four": 1},
    "enginelocation": {"front": 0, "rear": 1},
}
for column, mapping in binary_mappings.items():
    if not df[column].isin(mapping).all():
        raise ValueError(f"Unexpected value found in {column}")
    df[column] = df[column].map(mapping)
categorical_columns = df.select_dtypes(exclude="number").columns
for column in categorical_columns:
    initial_percentages = df[column].value_counts(normalize=True, dropna=False)
    rare_values = initial_percentages[initial_percentages <= 0.02].index
    df[column] = df[column].where(~df[column].isin(rare_values), "others")

    percentages = df[column].value_counts(normalize=True, dropna=False).mul(100)
    print(f"\n{column} percentage distribution:")
    print(percentages.map(lambda percentage: f"{percentage:.2f}%").to_string())

for column in categorical_columns:
    average_prices = df.groupby(column)["price"].mean()
    ranks = average_prices.rank(method="dense", ascending=False).astype(int)
    df[f"{column}_rank"] = df[column].map(ranks)
    print(f"\n{column} average price and rank:")
    print(pd.DataFrame({"average_price": average_prices, "rank": ranks}).sort_values("rank").to_string())

df = df.drop(columns=categorical_columns)

print(df.head())

X=df.drop('price',axis=1)
Y=df['price']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

scaler = StandardScaler()
X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index,
)
X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index,
)

selector = RFE(estimator=LinearRegression(), n_features_to_select=10)
selector.fit(X_train, Y_train)
selected_features = X_train.columns[selector.support_]
X_train = X_train.loc[:, selected_features]
X_test = X_test.loc[:, selected_features]

print(f"Selected 10 features: {selected_features.tolist()}")
print(f"X_train shape after RFE: {X_train.shape}")
print(f"X_test shape after RFE: {X_test.shape}")
print(f"Y_train shape: {Y_train.shape}")
print(f"Y_test shape: {Y_test.shape}")

model = LinearRegression()
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)

r_squared = r2_score(Y_test, Y_pred)
n = X_test.shape[0]
p = X_test.shape[1]
if n <= p + 1:
    raise ValueError(
        "Adjusted R-squared requires more test samples than predictors plus one."
    )
adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - p - 1)

print(f"Test R-squared: {r_squared:.4f}")
print(f"Test adjusted R-squared: {adjusted_r_squared:.4f}")

print(X_test.head())


