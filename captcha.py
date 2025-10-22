import tensorflow as tf

import json

import os

import numpy as np # still useful for general array ops, though StandardScaler/joblib removed



from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau



# --- configuration ---

RAW_DATA_PATH = "transformed_training_data.jsonl" # raw data

MODEL_PATH = "model.h5" # where model will be saved


def get_model():

    # Reintroducing Keras Normalization layer for unscaled inputs

    # Reverting to previous best unscaled model architecture and regularization

    model = tf.keras.Sequential([

        tf.keras.layers.Normalization(input_shape=(24,)),

        tf.keras.layers.Dense(16, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.005)), 

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(8, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.005)), 

        tf.keras.layers.Dense(2, activation='softmax') 

    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return model



def load_all_samples():


    inputs, outputs = [], []

    print(f"Loading raw data from: {RAW_DATA_PATH}")

    try:

        with open(RAW_DATA_PATH, 'r') as f:

            for line in f:

                if line.strip(): # Skip empty lines

                    sample = json.loads(line)

                    inputs.append(sample["input"])

                    outputs.append(sample["output"])

    except FileNotFoundError:

        print(f"Error: {RAW_DATA_PATH} not found. Please ensure raw training data exists.")

        return None, None

    except json.JSONDecodeError as e:

        print(f"Error decoding JSON from {RAW_DATA_PATH}: {e}. Please check your JSONL format.")

        return None, None



    if not inputs:

        print("No data points found in the raw data file. Exiting.")

        return None, None



    # Return as TensorFlow tensors directly

    return tf.convert_to_tensor(inputs, dtype=tf.float32), tf.convert_to_tensor(outputs, dtype=tf.float32)



def main():

    x, y = load_all_samples()



    if x is None: # Handle case where data loading failed

        return



    # Create fresh model

    model = get_model()





    norm_layer = model.layers[0]

    norm_layer.adapt(x) # Keras Normalization layer adapts to the data here



    # Define callbacks

    early = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=7, min_lr=0.0001)



    print(f"Training model on {len(x)} unscaled samples with Keras Normalization...")

    model.fit(x, y, epochs=300, validation_split=0.2, callbacks=[early, reduce_lr], verbose=1)



    # Save the trained model

    model.save(MODEL_PATH)

    print(f"Trained model saved to: {MODEL_PATH}")



    # No StandardScaler to save in this setup

    # joblib.dump(scaler, SCALER_MODEL_PATH)

    # print(f"StandardScaler saved to: {SCALER_MODEL_PATH}")



    print(f"Total samples processed: {len(x)}")



if __name__ == "__main__":

    main()