from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "credit_risk"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

DATA_HASH = "ac9ec88c978af873d82ec6aaa26b4cc2e61387722645c57a28880ad28b6fd355"
TRAIN_INDEX_HASH = "1e4bf0ef81484c883f7d6486eb658945a10e67f884dd5cdcdefa5ca7491a4abd"

COLUMN_NAMES = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_duration",
    "installment_rate",
    "personal_status_sex",
    "other_debtors_guarantors",
    "residence_duration",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "credit_risk"
]

METRIC = ["duration_months", "credit_amount", "age"]

CODES = {
    "checking_account_status": ["A11", "A12", "A13", "A14"],
    "credit_history": ["A30", "A31", "A32", "A33", "A34"],
    "purpose": ["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A47", "A48", "A49", "A410"],
    "savings_account": ["A61", "A62", "A63", "A64", "A65"],
    "employment_duration": ["A71", "A72", "A73", "A74", "A75"],
    "installment_rate": [1, 2, 3, 4],
    "personal_status_sex": ["A91", "A92", "A93", "A94"],
    "other_debtors_guarantors": ["A101", "A102", "A103"],
    "residence_duration": [1, 2, 3, 4],
    "property": ["A121", "A122", "A123", "A124"],
    "other_installment_plans": ["A141", "A142", "A143"],
    "housing": ["A151", "A152", "A153"],
    "existing_credits": [1, 2, 3, 4],
    "job": ["A171", "A172", "A173", "A174"],
    "dependents": [1, 2],
    "telephone": ["A191", "A192"],
    "foreign_worker": ["A201", "A202"],
}

GROUPS = ["age", "personal_status_sex", "foreign_worker"]

AGE_BINS = [-np.inf, 27, 33, 41, np.inf]

AGE_LABELS = [
    "bis 27",
    "über 27 bis 33",
    "über 33 bis 41",
    "über 41"
]
def load_data():
    """Loads and checks the German Credit Dataset."""

    # Resolve the dataset path relative to the project root
    data_path = Path(__file__).resolve().parent.parent / "data" / "german.data"

    # Normalize whitespace before verifying dataset integrity
    lines = data_path.read_text(encoding="utf-8").splitlines()
    canonical = "\n".join(" ".join(line.split()) for line in lines if line.strip())

    if sha256(canonical.encode()).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected dataset hash.")

    # Load the dataset
    df = pd.read_csv(data_path, sep=r"\s+", header=None)

    if df.shape != (1000, len(COLUMN_NAMES)):
        raise ValueError(f"Unexpected dimensions: {df.shape}")

    df.columns = COLUMN_NAMES
    df.index.name = "row_id"

    return df

def validate_schema(frame):
    # Verify column order and unique row identifiers
    if list(frame.columns) != COLUMN_NAMES or not frame.index.is_unique:
        raise ValueError("Spaltenfolge oder Zeilenindex ist ungültig.")

    # Check for missing values
    if frame.isna().any().any():
        raise ValueError("Fehlende Werte gefunden. Herkunft vor der Verarbeitung prüfen.")

    # Ensure positive values for numerical features
    if not frame[METRIC].gt(0).all().all():
        raise ValueError("Nicht positive Werte in metrischen Merkmalen gefunden.")

    # Verify categorical values and target labels
    for name, codes in {**CODES, TARGET_COLUMN: [1, 2]}.items():
        if not frame[name].isin(codes).all():
            raise ValueError(f"Unzulässige Ausprägung in {name}.")

def split_data(df):
    """Splits the dataset into training and test data."""

    df_train, df_test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN]
    )

    df_train, df_test = df_train.copy(), df_test.copy()

    # Verify consistency with the original training split
    signature = ",".join(map(str, df_train.index))

    if sha256(signature.encode()).hexdigest() != TRAIN_INDEX_HASH:
        raise ValueError("Trainingsindizes weichen ab.")

    # Validate subset sizes, separation and class distribution
    assert (len(df_train), len(df_test)) == (800, 200)
    assert df_train.index.intersection(df_test.index).empty
    assert df_train.index.union(df_test.index).equals(df.index)
    assert df_train[TARGET_COLUMN].value_counts().to_dict() == {1: 560, 2: 240}

    return df_train, df_test

def make_groups(X):
    """Copies the group attributes and adds the age group for evaluation."""

    groups = X[GROUPS].copy()

    groups["age_group"] = pd.cut(
        groups["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True,
        include_lowest=True
    )

    return groups

def prepare_training_data(df_train):
    """Prepares input features, target and group information."""

    X_train = df_train.drop(columns=TARGET_COLUMN).copy()
    y_train = df_train[TARGET_COLUMN].copy()

    groups_train = make_groups(X_train)

    assert y_train.notna().all()
    assert set(y_train.unique()) == {1, 2}

    y_train_model = y_train.eq(2).astype(int).rename("contract_problem")

    assert y_train_model.index.equals(y_train.index)
    assert y_train_model.eq(y_train.map({1: 0, 2: 1})).all()
    assert y_train_model.value_counts().to_dict() == {0: 560, 1: 240}

    assert X_train.index.equals(y_train.index)
    assert X_train.index.equals(groups_train.index)

    assert X_train.shape == (800, 20)
    assert groups_train.shape == (800, 4)

    return X_train, y_train, y_train_model, groups_train

def make_preprocessor(*, include_groups):
    """Erzeugt einen neuen, noch nicht angepassten Transformator."""

    excluded = set() if include_groups else set(GROUPS)

    numeric = [name for name in METRIC if name not in excluded]
    categorical = [name for name in CODES if name not in excluded]

    encoder = OneHotEncoder(
        categories=[CODES[name] for name in categorical],
        handle_unknown="error",
        drop=None,
        sparse_output=False
    )

    return ColumnTransformer(
        transformers=[
            ("metric", StandardScaler(), numeric),
            ("category", encoder, categorical)
        ],
        remainder="drop",
        verbose_feature_names_out=True
    ).set_output(transform="pandas")

def make_preprocessors():
    preprocessors = {
        "Mit Gruppenmerkmalen": make_preprocessor(include_groups=True),
        "Ohne Gruppenmerkmale": make_preprocessor(include_groups=False)
    }

    assert all(
        not hasattr(obj, "transformers_")
        for obj in preprocessors.values()
    )

    return preprocessors

def make_cv_splits(X_train, y_train_model):
    """Creates stratified cross-validation splits."""

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_splits = list(splitter.split(X_train, y_train_model))

    assert X_train.index.is_unique
    assert X_train.index.equals(y_train_model.index)
    assert len(cv_splits) == N_SPLITS

    return cv_splits