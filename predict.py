import joblib
import matplotlib.pyplot as plt
from load_data import load_fashion_mnist

def main():
    print("Loading model...")
    model = joblib.load("knn_model.pkl")

    print("Loading data...")
    _, _, X_test, y_test = load_fashion_mnist()

    print("Predicting sample images...")
    y_pred = model.predict(X_test)

    # Hiển thị 10 ảnh đầu
    plt.figure(figsize=(10, 3))
    for i in range(10):
        plt.subplot(2, 5, i+1)
        plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
        plt.title(f"Pred: {y_pred[i]}")
        plt.axis("off")

    plt.show()

if __name__ == "__main__":
    main()
