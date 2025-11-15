import pandas as pd

def load_fashion_mnist(train_path="fashion-mnist_train.csv",
                       test_path="fashion-mnist_test.csv"):

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Tách labels và features
    X_train = train_df.iloc[:, 1:].values / 255.0
    y_train = train_df.iloc[:, 0].values

    X_test = test_df.iloc[:, 1:].values / 255.0
    y_test = test_df.iloc[:, 0].values

    return X_train, y_train, X_test, y_test
