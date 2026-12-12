import numpy as np
from sklearn.preprocessing import StandardScaler as SkScaler
from common import load, Standardizer, FEATURES

def main():
    train, val = load("train"), load("val")
    print("Training shape:", train.shape)
    print(train["category_name"].value_counts().to_string())

    X_train = train[FEATURES].to_numpy(dtype=float)
    X_val = val[FEATURES].to_numpy(dtype=float)

    scaler = Standardizer().fit(X_train)
    Z_train = scaler.transform(X_train)
    Z_val = scaler.transform(X_val)

    reference = SkScaler().fit(X_train).transform(X_train)
    difference = np.abs(Z_train - reference).max()

    assert difference < 1e-12
    assert np.allclose(Z_train.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(Z_train.std(axis=0), 1, atol=1e-10)

    print("Maximum difference from sklearn:", difference)
    print("Training standardized means:", np.round(Z_train.mean(axis=0), 6))
    print("Training standardized stds:", np.round(Z_train.std(axis=0), 6))
    print("Validation means:", np.round(Z_val.mean(axis=0), 3))
    print("Task 1 verification: PASS")

if __name__ == "__main__":
    main()
