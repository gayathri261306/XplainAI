import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def preprocess_regression_data(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    category_maps = {}

    # Encode categorical columns
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype("category")
        category_maps[col] = list(X[col].cat.categories)
        X[col] = X[col].cat.codes

    # Convert boolean columns
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype(int)

    return X, y, category_maps


def get_regression_model(algo):

    if algo == "lr":
        return LinearRegression()

    elif algo == "dt":
        return DecisionTreeRegressor(random_state=42)

    elif algo == "xgb":
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=200,
            learning_rate=0.05,
            random_state=42
        )

    else:
        raise ValueError("Invalid regression algorithm")


def run_regression(df, target_col, algo):

    X, y, category_maps = preprocess_regression_data(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = get_regression_model(algo)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "MAE": round(mean_absolute_error(y_test, preds), 4),
        "MSE": round(mean_squared_error(y_test, preds), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 4)
    }

    return model, metrics, X_train, X.columns.tolist(), category_maps