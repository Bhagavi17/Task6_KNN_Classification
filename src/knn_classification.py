import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to CSV dataset")
    parser.add_argument("--target", default="species", help="Target column name")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors for KNN")
    args = parser.parse_args()

    if args.data:
        df = pd.read_csv(args.data)
    else:
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))

    print("Dataset loaded with shape:", df.shape)

    X = df.drop(columns=[args.target])
    y = df[args.target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    knn = KNeighborsClassifier(n_neighbors=args.k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    with open("outputs/metrics.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    if X.shape[1] == 2:
        from matplotlib.colors import ListedColormap
        X_train_plot = X_train[:, :2]
        X_test_plot = X_test[:, :2]
        knn_plot = KNeighborsClassifier(n_neighbors=args.k)
        knn_plot.fit(X_train_plot, y_train)
        h = .02
        x_min, x_max = X_train_plot[:, 0].min() - 1, X_train_plot[:, 0].max() + 1
        y_min, y_max = X_train_plot[:, 1].min() - 1, X_train_plot[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        Z = knn_plot.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        plt.figure()
        cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
        cmap_bold = ['red', 'green', 'blue']
        plt.contourf(xx, yy, Z, cmap=cmap_light)
        sns.scatterplot(x=X_train_plot[:, 0], y=X_train_plot[:, 1], hue=y_train, palette=cmap_bold, edgecolor='k')
        plt.title(f"KNN Decision Boundaries (k={args.k})")
        plt.savefig("outputs/decision_boundaries.png")
        plt.close()

if __name__ == "__main__":
    main()
