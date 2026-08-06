# data loader
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset Path
DATASET_PATH = "/content/drive/MyDrive/AlzheimerDataset/AugmentedAlzheimerDataset"

# Image Parameters
IMAGE_SIZE = (96, 96)
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2


def load_data():
    """
    Loads training and validation datasets.
    """

    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VALIDATION_SPLIT
    )

    train_data = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )

    val_data = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    classes = list(train_data.class_indices.keys())

    return train_data, val_data, classes
