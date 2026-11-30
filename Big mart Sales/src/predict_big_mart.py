from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==========================================
# BIG MART SALES PREDICTION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "Test.csv"

MODEL_PATH = (
    ROOT_DIR / "models" / "Big_Mart_Sales_Model_Bundle.joblib"
)

OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_PATH = (
    OUTPUT_DIR / "Big_Mart_Sales_Predictions.csv"
)


def prepare_features(df, bundle):
    """Clean and prepare test data using saved training mappings."""

    df = df.copy()

    # 1. Standardize Item Fat Content
    fat_mapping = {
        "LF": "Low Fat",
        "low fat": "Low Fat",
        "reg": "Regular"
    }

    df["Item_Fat_Content"] = (
        df["Item_Fat_Content"].replace(fat_mapping)
    )

    # 2. Fill Missing Item Weight
    df["Item_Weight"] = (
        df["Item_Weight"]
        .fillna(
            df["Item_Identifier"].map(
                bundle["weight_by_item"]
            )
        )
        .fillna(bundle["weight_global_median"])
    )

    # 3. Fill Missing Outlet Size
    group_keys = pd.Series(
        list(zip(
            df["Outlet_Type"],
            df["Outlet_Location_Type"]
        )),
        index=df.index
    )

    group_fill = group_keys.map(
        bundle["outlet_size_by_group"]
    )

    type_fill = df["Outlet_Type"].map(
        bundle["outlet_size_by_type"]
    )

    df["Outlet_Size"] = (
        df["Outlet_Size"]
        .fillna(group_fill)
        .fillna(type_fill)
        .fillna(bundle["outlet_size_global_mode"])
    )

    # 4. Replace Zero Item Visibility
    zero_mask = df["Item_Visibility"] == 0

    item_fill = df["Item_Identifier"].map(
        bundle["visibility_by_item"]
    )

    type_fill = df["Item_Type"].map(
        bundle["visibility_by_type"]
    )

    replacement = (
        item_fill
        .fillna(type_fill)
        .fillna(bundle["visibility_global_median"])
    )

    df.loc[zero_mask, "Item_Visibility"] = (
        replacement.loc[zero_mask]
    )

    # 5. Create Item Category
    category_mapping = {
        "FD": "Food",
        "DR": "Drinks",
        "NC": "Non-Consumable"
    }

    df["Item_Category"] = (
        df["Item_Identifier"]
        .str[:2]
        .map(category_mapping)
    )

    # 6. Correct Non-Consumable Fat Content
    df.loc[
        df["Item_Category"] == "Non-Consumable",
        "Item_Fat_Content"
    ] = "Non-Edible"

    # 7. Create Visibility Mean Ratio
    visibility_mean = df["Item_Identifier"].map(
        bundle["full_visibility_mean"]
    )

    fallback_ratio = (
        df["Item_Visibility"] /
        bundle["overall_full_visibility_mean"]
    )

    df["Item_Visibility_MeanRatio"] = (
        df["Item_Visibility"] / visibility_mean
    ).fillna(fallback_ratio)

    return df


def main():

    print("=" * 45)
    print("BIG MART SALES PREDICTION")
    print("=" * 45)

    # Check Required Files
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {MODEL_PATH}"
        )

    # Load Model Bundle
    bundle = joblib.load(MODEL_PATH)

    print("\nModel loaded:", bundle["model_name"])

    # Load Test Dataset
    test_raw = pd.read_csv(DATA_PATH)

    print("Test Dataset Shape:", test_raw.shape)

    # Prepare Features
    test_clean = prepare_features(test_raw, bundle)

    if test_clean.isnull().sum().sum() > 0:
        raise ValueError("Missing values remain after preprocessing.")

    # Remove Identifier from Model Input
    X_test = test_clean.drop(
        columns=["Item_Identifier"]
    )

    # Apply Saved Preprocessor
    X_processed = bundle["preprocessor"].transform(
        X_test
    )

    # Generate Predictions
    predictions = bundle["model"].predict(
        X_processed
    )

    # Prevent Negative Sales Predictions
    predictions = np.clip(
        predictions,
        a_min=0,
        a_max=None
    )

    # Create Submission DataFrame
    submission = pd.DataFrame({
        "Item_Identifier": test_raw["Item_Identifier"],
        "Outlet_Identifier": test_raw["Outlet_Identifier"],
        "Item_Outlet_Sales": predictions
    })

    # Save Predictions
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    submission.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nPrediction completed successfully!")
    print("Total Predictions:", len(submission))
    print("Output File:", OUTPUT_PATH)

    print("\nPrediction Summary:")
    print(submission["Item_Outlet_Sales"].describe())

    print("\nFirst 5 Predictions:")
    print(submission.head())

    print("\n" + "=" * 45)


if __name__ == "__main__":
    main()
