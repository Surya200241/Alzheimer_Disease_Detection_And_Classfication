# training
from data_loader import load_data, DATASET_PATH
from model import build_model
from visualize import (
    show_images,
    plot_dataset_distribution,
    plot_accuracy,
    plot_loss
)
from evaluate import evaluate_model


def main():

    print("=" * 60)
    print(" Alzheimer's Disease Classification Model Training ")
    print("=" * 60)

    # -------------------------------------------------
    # Load Dataset
    # -------------------------------------------------
    print("\nLoading dataset...")

    train_data, val_data, classes = load_data()

    print("\nClasses Found:")
    print(classes)

    # -------------------------------------------------
    # Visualize Dataset
    # -------------------------------------------------
    print("\nDisplaying sample images...")

    show_images(train_data, classes)

    print("\nDisplaying dataset distribution...")

    plot_dataset_distribution(DATASET_PATH)

    # -------------------------------------------------
    # Build Model
    # -------------------------------------------------
    print("\nBuilding CNN Model...")

    model = build_model()

    model.summary()

    # -------------------------------------------------
    # Train Model
    # -------------------------------------------------
    print("\nTraining Started...\n")

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=50,
        verbose=1
    )

    # -------------------------------------------------
    # Save Model
    # -------------------------------------------------
    print("\nSaving Model...")

    model.save("../models/alzheimer_model.h5")

    print("Model saved successfully!")

    # -------------------------------------------------
    # Plot Training Results
    # -------------------------------------------------
    print("\nGenerating Accuracy Graph...")

    plot_accuracy(history)

    print("\nGenerating Loss Graph...")

    plot_loss(history)

    # -------------------------------------------------
    # Evaluate Model
    # -------------------------------------------------
    print("\nEvaluating Model...")

    evaluate_model(
        model,
        val_data,
        classes
    )

    print("\nTraining Completed Successfully!")


if __name__ == "__main__":
    main()
