import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import cv2

def build_base_network(input_shape):
    inputs=Input(shape=input_shape)
    x=layers.Conv2D(32,(3, 3), activation='relu', padding='same')(inputs)
    x=layers.MaxPooling2D((2, 2))(x)
    x=layers.Conv2D(64, (3, 3),activation='relu', padding='same')(x)
    x=layers.MaxPooling2D((2, 2))(x)
    x=layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.Dense(128, activation='relu')(x)
    x=layers.Lambda(lambda v:tf.math.l2_normalize(v, axis=1))(x)
    return Model(inputs, x, name="base_network")

def build_siamese_model(input_shape):
    base_network=build_base_network(input_shape)
    input_a=Input(shape=input_shape, name='input_a')
    input_b=Input(shape=input_shape, name='input_b')
    embedding_a=base_network(input_a)
    embedding_b=base_network(input_b)
    distance=layers.Lambda(
        lambda tensors: tf.norm(tensors[0] - tensors[1], axis=1, keepdims=True))([embedding_a, embedding_b])
    similarity=layers.Dense(1, activation='sigmoid', name='similarity')(distance)
    model=Model(inputs=[input_a, input_b], outputs=similarity)
    return model, base_network

def load_and_preprocess_cvl(img_path, target_size=(128, 128)):
    img=cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {img_path}")    
    h, w=img.shape
    scale=min(target_size[0] / h, target_size[1] / w)
    new_h, new_w=int(h * scale), int(w * scale)
    resized=cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)    
    pad_h=target_size[0] - new_h
    pad_w=target_size[1] - new_w
    top, bottom=pad_h // 2, pad_h - (pad_h // 2)
    left, right=pad_w // 2, pad_w - (pad_w // 2)
    padded=cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=255)    
    padded=padded.astype(np.float32) / 255.0
    return padded[..., np.newaxis]

def two_writers(data_dir, writer1_name, writer2_name, img_size=(128, 128), max_pairs_per_writer=100, balance_ratio=1.0):
    print(f"Loading data for writers: {writer1_name}, {writer2_name}")
    writer_dict={}    
    for writer_folder in [writer1_name, writer2_name]:
        folder_path=os.path.join(data_dir, writer_folder)
        if os.path.isdir(folder_path):
            img_paths=[
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
            if len(img_paths) >= 2:
                writer_dict[writer_folder]=img_paths
            else:
                raise ValueError(f"Writer {writer_folder} has less than 2 images")
    writers=list(writer_dict.keys())
    print(f"Loaded {len(writers)} writers: {writers}")
    X_a, X_b, y=[], [], []
    for writer in tqdm(writers, desc="Positive"):
        img_paths=writer_dict[writer]
        n=len(img_paths)
        pairs_created=0
        for _ in range(min(max_pairs_per_writer, n * (n - 1) // 2)):
            i, j=random.sample(range(n), 2)
            img1=load_and_preprocess_cvl(img_paths[i], img_size)
            img2=load_and_preprocess_cvl(img_paths[j], img_size)
            X_a.append(img1)
            X_b.append(img2)
            y.append(1.0)
            pairs_created += 1
            if pairs_created >= max_pairs_per_writer:
                break
    num_pos=len(y)
    num_neg_target=int(num_pos * balance_ratio)
    attempts=0
    max_attempts=num_neg_target * 5
    with tqdm(total=num_neg_target, desc="Negative") as pbar:
        while len(y) - num_pos < num_neg_target and attempts < max_attempts:
            writer1, writer2=random.sample(writers, 2)
            img1_path=random.choice(writer_dict[writer1])
            img2_path=random.choice(writer_dict[writer2])
            img1=load_and_preprocess_cvl(img1_path, img_size)
            img2=load_and_preprocess_cvl(img2_path, img_size)
            X_a.append(img1)
            X_b.append(img2)
            y.append(0.0)
            pbar.update(1)
            attempts+=1
    return (np.array(X_a), np.array(X_b)), np.array(y)

#--------------------------- two_writers function ends ---------------------------------

if __name__=="__main__":
    CVL_TRAIN_PATH="CVL_Dataset2"
    WRITER1_NAME="writer_001"
    WRITER2_NAME="writer_002"

    IMG_SIZE=(128, 128, 1)
    BATCH_SIZE=16
    EPOCHS=20
    (X_a, X_b), y=two_writers(
        data_dir=CVL_TRAIN_PATH,
        writer1_name=WRITER1_NAME,
        writer2_name=WRITER2_NAME,
        img_size=(128, 128),
        max_pairs_per_writer=100,
        balance_ratio=1.0
    )

    print(f"Total pairs: {len(y)} | Positive: {int(np.sum(y))} | Negative: {len(y) - int(np.sum(y))}")

    (X_a_train, X_a_val, X_b_train, X_b_val,
     y_train, y_val)=train_test_split(
        X_a, X_b, y, test_size=0.2, random_state=42, stratify=y
    )
    siamese_model, base_network=build_siamese_model(IMG_SIZE)
    siamese_model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    history=siamese_model.fit(
        [X_a_train, X_b_train], y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=([X_a_val, X_b_val], y_val),
        verbose=1
    )

    siamese_model.save("siamese_two_writers.h5")
    base_network.save("embedding_model.h5")
    print("Model saved as 'siamese_two_writers.h5'")

    sample_a=X_a_val[0:1]
    sample_b=X_b_val[0:1]
    similarity_score=siamese_model.predict([sample_a, sample_b])[0][0]
    print(f"Predicted similarity score: {similarity_score}")
    if similarity_score > 0.6:
        print("Likely same writer")
    elif similarity_score > 0.45:
        print("Not sure") 
    else:
        print("Likely different writers")