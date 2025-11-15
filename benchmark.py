import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from load_data import load_fashion_mnist
import psutil
import os

def measure_memory():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def benchmark_knn(k=5):
    print("Loading data...")
    X_train, y_train, X_test, y_test = load_fashion_mnist()
    
    # Đo RAM trước khi train
    mem_before = measure_memory()

    print("Creating model...")
    model = KNeighborsClassifier(
        n_neighbors=k,
        algorithm="brute",
        metric="minkowski",
        p=2
    )

    print("Training model (lazy learning)...")
    start_train = time.time()
    model.fit(X_train, y_train)
    end_train = time.time()

    train_time = end_train - start_train

    # Đo RAM sau khi train
    mem_after = measure_memory()

    print("Predicting...")
    start_pred = time.time()
    y_pred = model.predict(X_test)
    end_pred = time.time()

    pred_time = end_pred - start_pred
    accuracy = accuracy_score(y_test, y_pred)

    throughput = len(X_test) / pred_time 

    print("\nBENCHMARK RESULT")
    print(f"• Accuracy: {accuracy:.4f}")
    print(f"• Training time: {train_time:.4f} sec")
    print(f"• Prediction time: {pred_time:.4f} sec")
    print(f"• Throughput: {throughput:.2f} samples/sec")
    print(f"• RAM before: {mem_before:.2f} MB")
    print(f"• RAM after: {mem_after:.2f} MB")
    print(f"• RAM used: {mem_after - mem_before:.2f} MB")

if __name__ == "__main__":
    benchmark_knn(k=5)
