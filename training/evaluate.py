# evaluate
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


def evaluate_model(model, val_data, classes):
    """
    Evaluate the trained model on the validation dataset.
    """

    # Reset validation generator
    val_data.reset()

    # Predict
    predictions = model.predict(val_data)

    # Predicted labels
    y_pred = np.argmax(predictions, axis=1)

    # True labels
    y_true = val_data.classes

    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)

    print("\nValidation Accuracy: {:.2f}%".format(accuracy * 100))

    # Classification Report
    print("\nClassification Report\n")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=classes
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()
    plt.show()

    return accuracy
