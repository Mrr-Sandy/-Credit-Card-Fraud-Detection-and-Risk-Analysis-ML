import numpy as np
import pandas as pd

rng = np.random.default_rng(42)


def make_normal(n):
    # normal customers spend a few hundred rupees, mostly in the daytime
    avg_spending = rng.integers(300, 1500, size=n)
    amount = avg_spending * rng.uniform(0.3, 1.6, size=n)
    hour = rng.integers(8, 23, size=n)
    txn_count = rng.choice([1, 1, 1, 2, 2, 3], size=n)
    new_location = rng.choice([0, 1], size=n, p=[0.95, 0.05])

    # about 8% of normal transactions look unusual but are genuine:
    # a big purchase, a late-night order, a burst of payments or a trip
    odd = rng.random(n) < 0.08
    amount = np.where(odd & (rng.random(n) < 0.6), avg_spending * rng.uniform(2, 14, size=n), amount)
    hour = np.where(odd & (rng.random(n) < 0.5), rng.integers(0, 24, size=n), hour)
    txn_count = np.where(odd & (rng.random(n) < 0.4), rng.integers(3, 7, size=n), txn_count)
    new_location = np.where(odd & (rng.random(n) < 0.4), 1, new_location)

    data = pd.DataFrame({
        "amount": amount.round(2),
        "hour": hour,
        "txn_count_1h": txn_count,
        "avg_spending": avg_spending,
        "new_location": new_location,
        "txn_type": rng.choice(["online", "pos", "atm"], size=n, p=[0.4, 0.5, 0.1]),
        "is_fraud": 0,
    })
    return data


def make_fraud(n):
    # fraud: big amount, late night, many transactions quickly, new place
    avg_spending = rng.integers(300, 1500, size=n)
    amount = rng.integers(20000, 50000, size=n).astype(float)
    hour = rng.choice([0, 1, 2, 3, 4, 23], size=n)
    txn_count = rng.integers(4, 9, size=n)
    new_location = rng.choice([0, 1], size=n, p=[0.1, 0.9])

    # about 40% of fraud is subtle and hides among normal activity:
    # smaller amounts, daytime, few transactions, sometimes the usual place
    subtle = rng.random(n) < 0.40
    amount = np.where(subtle, avg_spending * rng.uniform(2, 12, size=n), amount)
    hour = np.where(subtle & (rng.random(n) < 0.6), rng.integers(7, 23, size=n), hour)
    txn_count = np.where(subtle, rng.integers(1, 5, size=n), txn_count)
    new_location = np.where(subtle, rng.choice([0, 1], size=n, p=[0.45, 0.55]), new_location)

    data = pd.DataFrame({
        "amount": np.round(amount, 2),
        "hour": hour,
        "txn_count_1h": txn_count,
        "avg_spending": avg_spending,
        "new_location": new_location,
        "txn_type": rng.choice(["online", "pos", "atm"], size=n, p=[0.7, 0.1, 0.2]),
        "is_fraud": 1,
    })
    return data


def make_dataset(total=5000, fraud_share=0.05):
    n_fraud = int(total * fraud_share)
    n_normal = total - n_fraud

    df = pd.concat([make_normal(n_normal), make_fraud(n_fraud)])
    # shuffle so fraud rows are not all at the bottom
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("data/transactions.csv", index=False)
    print("saved", len(df), "rows to data/transactions.csv")
    print(df["is_fraud"].value_counts())
