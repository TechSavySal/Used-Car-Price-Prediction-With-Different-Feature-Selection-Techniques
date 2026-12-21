from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE, RFECV, SelectKBest, f_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
csv_path = Path(__file__).resolve().with_name("CarPrice_Assignment.csv")
df = pd.read_csv(csv_path)

#Dropping insignicant columns like car_ID
df.drop("car_ID",inplace=True,axis=1)
print(df['symboling'].value_counts())

#Creating a new column Brand from CarName column with only Brand and not model
df["Brand"] = df["CarName"].str.split().str[0].str.lower()

#making Brand lowercased and correcting the wrong values
brand_aliases = {
    "maxda": "mazda",
    "porcshce": "porsche",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
}
df["Brand"] = df["Brand"].replace(brand_aliases)

#Dropping the insignificant CarName column
df.drop(columns=["CarName"], inplace=True)

#Encoding the columns with exactly two values as 0 and 1
binary_mappings = {
    "fueltype": {"gas": 0, "diesel": 1},
    "aspiration": {"std": 0, "turbo": 1},
    "doornumber": {"two": 0, "four": 1},
    "enginelocation": {"front": 0, "rear": 1},
}
for column, mapping in binary_mappings.items():
    df[column] = df[column].map(mapping)
print(df.head())

#Print each non numeric column and their percentage of rows
non_numeric_columns = df.select_dtypes(exclude="number").columns
for column in non_numeric_columns:
    percentages = df[column].value_counts(normalize=True, dropna=False).mul(100)
    print(f"\n{column} category percentages:")
    print(percentages.map(lambda percentage: f"{percentage:.2f}%").to_string())


#Group values occuring in 2% or fewer of the rows as others
non_numeric_columns = df.select_dtypes(exclude="number").columns
for column in non_numeric_columns:
    initial_percentages = df[column].value_counts(normalize=True, dropna=False)
    rare_values = initial_percentages[initial_percentages <= 0.02].index
    df[column] = df[column].where(~df[column].isin(rare_values), "others")

    percentages = df[column].value_counts(normalize=True, dropna=False).mul(100)
    print(f"\n{column} category percentages:")
    print(percentages.map(lambda percentage: f"{percentage:.2f}%").to_string())

#Create price-based rank columns for each non-numeric column
for column in non_numeric_columns:
    average_prices = df.groupby(column)["price"].mean()
    ranks = average_prices.rank(method="dense", ascending=False).astype(int)
    df[f"{column}_rank"] = df[column].map(ranks)
    print(f"\n{column} average price and rank:")
    print(
        pd.DataFrame({"average_price": average_prices, "rank": ranks})
        .sort_values("rank")
        .to_string()
    )

#Drop original non-numeric columns after creating their numeric rank columns
df.drop(columns=non_numeric_columns, inplace=True)
print("\nDataframe after dropping non-numeric columns:")
print(df.head())

#Drop the target column from the dataset and then splitting the data using train test split
X=df.drop('price',axis=1)
y=df['price']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#Using Standard Scaler
scaler=StandardScaler()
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
print(X_train.head())

#Applying Feature Selection using RFE(Recursive Feature Elimination)
model=LinearRegression()
rfe=RFE(estimator=model, n_features_to_select=10)

rfe.fit(X_train,y_train)
selected_features = X_train.columns[rfe.support_]
print(f"Selected features: {selected_features.tolist()}")
print("RFE feature rankings:")
print(pd.Series(rfe.ranking_, index=X_train.columns).sort_values().to_string())
y_pred=rfe.predict(X_test)

#Calculating R squared and adjusted R squared
r_squared_train=rfe.score(X_train,y_train)
r_squared_test=r2_score(y_test,y_pred)
p = len(selected_features)
n_train = X_train.shape[0]
n_test = X_test.shape[0]

if n_train <= p + 1 or n_test <= p + 1:
    raise ValueError("Adjusted R-squared requires more samples than predictors plus one in each split.")

adjusted_r_squared_train = 1 - (1 - r_squared_train) * (n_train - 1) / (n_train - p - 1)
adjusted_r_squared_test = 1 - (1 - r_squared_test) * (n_test - 1) / (n_test - p - 1)


#Apply SelectKBest filter selection with the same 10-feature limit
select_k_best = SelectKBest(score_func=f_regression, k=10)
select_k_best.fit(X_train, y_train)
k_best_features = X_train.columns[select_k_best.get_support()]
print(f"SelectKBest features: {k_best_features.tolist()}")

X_train_kbest = select_k_best.transform(X_train)
X_test_kbest = select_k_best.transform(X_test)
kbest_model = LinearRegression()
kbest_model.fit(X_train_kbest, y_train)
y_pred_kbest = kbest_model.predict(X_test_kbest)
r_squared_train_kbest = kbest_model.score(X_train_kbest, y_train)
r_squared_test_kbest = r2_score(y_test, y_pred_kbest)
adjusted_r_squared_train_kbest = 1 - (1 - r_squared_train_kbest) * (n_train - 1) / (n_train - p - 1)
adjusted_r_squared_test_kbest = 1 - (1 - r_squared_test_kbest) * (n_test - 1) / (n_test - p - 1)

#Apply RFECV and choose the feature count with 5-fold cross-validation
rfecv = RFECV(
    estimator=LinearRegression(),
    step=1,
    cv=5,
    scoring="r2",
    min_features_to_select=1,
)
rfecv.fit(X_train, y_train)
rfecv_features = X_train.columns[rfecv.support_]
print(f"RFECV selected {len(rfecv_features)} features: {rfecv_features.tolist()}")

y_pred_rfecv = rfecv.predict(X_test)
r_squared_train_rfecv = rfecv.score(X_train, y_train)
r_squared_test_rfecv = r2_score(y_test, y_pred_rfecv)
p_rfecv = len(rfecv_features)
if n_train <= p_rfecv + 1 or n_test <= p_rfecv + 1:
    raise ValueError("RFECV adjusted R-squared requires more samples than selected predictors plus one.")
adjusted_r_squared_train_rfecv = 1 - (1 - r_squared_train_rfecv) * (n_train - 1) / (n_train - p_rfecv - 1)
adjusted_r_squared_test_rfecv = 1 - (1 - r_squared_test_rfecv) * (n_test - 1) / (n_test - p_rfecv - 1)

#Fit regularized models on all scaled features
lasso_model = Lasso(alpha=1.0, max_iter=10000)
lasso_model.fit(X_train, y_train)
y_pred_lasso = lasso_model.predict(X_test)
r_squared_train_lasso = lasso_model.score(X_train, y_train)
r_squared_test_lasso = r2_score(y_test, y_pred_lasso)
p_lasso = int((lasso_model.coef_ != 0).sum())
if n_train <= p_lasso + 1 or n_test <= p_lasso + 1:
    raise ValueError("Lasso adjusted R-squared requires more samples than nonzero predictors plus one.")
adjusted_r_squared_train_lasso = 1 - (1 - r_squared_train_lasso) * (n_train - 1) / (n_train - p_lasso - 1)
adjusted_r_squared_test_lasso = 1 - (1 - r_squared_test_lasso) * (n_test - 1) / (n_test - p_lasso - 1)
print(f"Lasso nonzero features ({p_lasso}): {X_train.columns[lasso_model.coef_ != 0].tolist()}")

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)
y_pred_ridge = ridge_model.predict(X_test)
r_squared_train_ridge = ridge_model.score(X_train, y_train)
r_squared_test_ridge = r2_score(y_test, y_pred_ridge)
p_ridge = X_train.shape[1]
if n_train <= p_ridge + 1 or n_test <= p_ridge + 1:
    raise ValueError("Ridge adjusted R-squared requires more samples than predictors plus one.")
adjusted_r_squared_train_ridge = 1 - (1 - r_squared_train_ridge) * (n_train - 1) / (n_train - p_ridge - 1)
adjusted_r_squared_test_ridge = 1 - (1 - r_squared_test_ridge) * (n_test - 1) / (n_test - p_ridge - 1)

comparison = pd.DataFrame(
    {
        "train R-squared": [r_squared_train, r_squared_train_kbest, r_squared_train_rfecv, r_squared_train_lasso, r_squared_train_ridge],
        "train adjusted R-squared": [adjusted_r_squared_train, adjusted_r_squared_train_kbest, adjusted_r_squared_train_rfecv, adjusted_r_squared_train_lasso, adjusted_r_squared_train_ridge],
        "test R-squared": [r_squared_test, r_squared_test_kbest, r_squared_test_rfecv, r_squared_test_lasso, r_squared_test_ridge],
        "test adjusted R-squared": [adjusted_r_squared_test, adjusted_r_squared_test_kbest, adjusted_r_squared_test_rfecv, adjusted_r_squared_test_lasso, adjusted_r_squared_test_ridge],
    },
    index=[
        "RFE (10 features)",
        "SelectKBest (10 features)",
        f"RFECV ({p_rfecv} features)",
        f"Lasso ({p_lasso} nonzero features)",
        f"Ridge ({p_ridge} features)",
    ],
)
print("\nFeature selection and regression model comparison:")
print(comparison.to_string(float_format=lambda score: f"{score:.4f}"))
