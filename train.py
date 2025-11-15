import time
from load_data import load_fashion_mnist
from model import create_knn
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("Loading data...")
    X_train, y_train, X_test, y_test = load_fashion_mnist()

    # Giảm dữ liệu để chạy nhanh
    N = 10000
    X_train_small = X_train[:N]
    y_train_small = y_train[:N]

    print("Creating model...")
    model = create_knn(k=5)

    print("Training KNN...")
    start = time.time()
    model.fit(X_train_small, y_train_small)
    end = time.time()

    print(f"Training time: {end - start:.2f} sec")

    print("Predicting...")
    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    import joblib
    joblib.dump(model, "knn_model.pkl")
    print("Model saved to knn_model.pkl")

if __name__ == "__main__":
    main()
