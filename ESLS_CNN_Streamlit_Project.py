# CNN Image Classification (MNIST) and Streamlit Student Marks Calculator
# Run Part A: python ESLS_CNN_Streamlit_Project.py
# Run Part B: python -m streamlit run ESLS_CNN_Streamlit_Project.py

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


# ===== PART A: CNN =====
def show_images(images, actual, predicted, indexes, title):
    """Show 5 images with their actual and predicted digits."""
    plt.figure(figsize=(10, 3))
    for position, i in enumerate(indexes[:5]):
        plt.subplot(1, 5, position + 1)
        plt.imshow(images[i].squeeze(), cmap="gray")
        plt.title(f"Actual {actual[i]}\nPredicted {predicted[i]}")
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def run_cnn():
    # Imported here so the Streamlit app can run without TensorFlow
    from tensorflow import keras
    from tensorflow.keras import layers

    # 1. Load and understand the data
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Train:", x_train.shape, "Test:", x_test.shape)
    print("Classes:", np.unique(y_train))

    # 2. Preprocess: scale pixels to 0-1, add channel dimension
    x_train = x_train[..., np.newaxis] / 255.0
    x_test = x_test[..., np.newaxis] / 255.0

    # 3. Build and train the CNN
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    model.summary()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(x_train, y_train, epochs=5,
                        batch_size=64, validation_split=0.1)

    # 4. Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")
    predicted = model.predict(x_test).argmax(axis=1)

    # 5. Accuracy and loss graphs
    for metric in ["accuracy", "loss"]:
        plt.plot(history.history[metric], label="Training")
        plt.plot(history.history["val_" + metric], label="Validation")
        plt.title(metric.title())
        plt.xlabel("Epoch (starting at 0)")
        plt.ylabel(metric.title())
        plt.legend()
        plt.show()

    # 6. Correct and incorrect predictions
    correct = np.where(predicted == y_test)[0]
    wrong = np.where(predicted != y_test)[0]
    show_images(x_test, y_test, predicted, correct, "Correct predictions")
    show_images(x_test, y_test, predicted, wrong, "Incorrect predictions")


# ===== PART B: STREAMLIT APP =====
def get_grade(percentage):
    """Return the grade for a percentage."""
    if percentage >= 90:
        return "A+"
    if percentage >= 75:
        return "A"
    if percentage >= 60:
        return "B"
    if percentage >= 50:
        return "C"
    return "D"


def run_app():
    st.title("Student Marks Calculator")
    st.write("Enter your name and marks (0 to 100), then click Calculate. "
             "You need at least 35 in every subject to pass.")

    name = st.text_input("Student name")
    subjects = ["Maths", "Science", "English",
                "Computer Science", "Social Studies"]
    marks = {}
    for subject in subjects:
        marks[subject] = st.number_input(subject, min_value=0, max_value=100,
                                         value=None, step=1)

    if st.button("Calculate"):
        if not name.replace(" ", "").replace(".", "").isalpha():
            st.error("Please enter a valid name (letters only).")
        elif None in marks.values():
            st.error("Please enter marks for all subjects.")
        else:
            total = sum(marks.values())
            percentage = total / len(subjects)
            failed = [s for s, m in marks.items() if m < 35]

            st.subheader(f"Result for {name}")
            st.write(f"Total: {total} / {len(subjects) * 100}")
            st.write(f"Percentage: {percentage:.2f}%")
            if failed:
                st.error("Result: Fail in " + ", ".join(failed))
            else:
                st.success(f"Result: Pass, Grade {get_grade(percentage)}")
            st.bar_chart(marks)


if st.runtime.exists():
    run_app()
else:
    run_cnn()