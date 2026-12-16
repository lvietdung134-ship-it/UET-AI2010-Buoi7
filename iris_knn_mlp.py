"""Hoạt động Buổi 7/8: Demo phân loại hoa Iris bằng scikit-learn (k-NN và MLP)."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"So mau train / test: {len(X_tr)} / {len(X_te)}")
    print(f"Cac lop: {list(iris.target_names)}\n")

    models = {
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "MLP (16, 8)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
        ),
    }

    for name, model in models.items():
        model.fit(X_tr, y_tr)
        train_acc = model.score(X_tr, y_tr)
        y_pred = model.predict(X_te)
        test_acc = accuracy_score(y_te, y_pred)
        cv_scores = cross_val_score(model, X, y, cv=5)

        print(f"=== {name} ===")
        print(f"Train accuracy: {train_acc:.3f}")
        print(f"Test accuracy : {test_acc:.3f}")
        print(f"5-fold CV     : {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_te, y_pred))
        print(classification_report(y_te, y_pred, target_names=iris.target_names))


if __name__ == "__main__":
    main()
