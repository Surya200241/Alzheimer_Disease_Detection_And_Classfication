# model
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    SeparableConv2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense
)


def build_model():
    """
    Builds and compiles the CNN model for Alzheimer's Disease Classification.
    """

    model = Sequential([

        Input(shape=(96, 96, 3)),

        Conv2D(16, (3, 3), activation='relu'),
        MaxPooling2D(),

        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(),

        SeparableConv2D(64, (3, 3), activation='relu', padding='same'),
        SeparableConv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(),

        SeparableConv2D(128, (3, 3), activation='relu', padding='same'),
        SeparableConv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(),
        Dropout(0.2),

        Flatten(),

        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),

        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(4, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()
