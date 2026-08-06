# visualize
import os
import numpy as np
import matplotlib.pyplot as plt
from random import randint


def show_images(generator, classes):
    """
    Display random images from the training dataset.
    """

    labels = dict(zip(range(len(classes)), classes))

    images, labels_batch = next(generator)

    plt.figure(figsize=(10, 10))

    for i in range(9):
        plt.subplot(3, 3, i + 1)

        index = randint(0, len(images) - 1)

        plt.imshow(images[index])
        plt.axis("off")
        plt.title(labels[np.argmax(labels_batch[index])])

    plt.tight_layout()
    plt.show()


def plot_dataset_distribution(dataset_path):
    """
    Plot the number of images in each class.
    """

    data = {}

    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)

        if os.path.isdir(class_path):
            data[class_name] = len(os.listdir(class_path))

    plt.figure(figsize=(10, 5))
    plt.bar(data.keys(), data.values(), color="skyblue")

    plt.title("Dataset Distribution")
    plt.xlabel("Classes")
    plt.ylabel("Number of Images")

    plt.xticks(rotation=15)

    plt.tight_layout()
    plt.show()


def plot_accuracy(history):
    """
    Plot training and validation accuracy.
    """

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()
    plt.show()


def plot_loss(history):
    """
    Plot training and validation loss.
    """

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()
    plt.show()
