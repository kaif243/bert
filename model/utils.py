import pandas as pd

def load_data():

    fake_df = pd.read_csv(
        "data/Fake.csv"
    )

    true_df = pd.read_csv(
        "data/True.csv"
    )

    fake_df["label"] = "Fake"
    true_df["label"] = "Real"

    df = pd.concat(
        [fake_df, true_df],
        ignore_index=True
    )

    return df