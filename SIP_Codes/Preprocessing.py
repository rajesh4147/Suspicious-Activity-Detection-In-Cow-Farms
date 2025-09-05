import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense
from tensorflow.keras import Input, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
import numpy as np
import argparse
import pickle
import os
from PIL import Image

# Argument parser
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, help="path to input dataset")
ap.add_argument("--model", required=True, help="path to output serialized model")
ap.add_argument("--label-bin", required=True, help="path to output label binarizer")
ap.add_argument("--epochs", type=int, default=20, help="# of epochs to train our network for")  # Increased to 20
ap.add_argument("--plot", type=str, default="plot.png", help="path to output loss/accuracy plot")
args = vars(ap.parse_args())

# Ensure the model file has a valid extension
if not (args["model"].endswith(".keras") or args["model"].endswith(".h5")):
    args["model"] += ".keras"

# Initialize the set of labels
LABELS = ["Suspicious"]

# Initialize the data augmentation object
trainAug = ImageDataGenerator(
    rotation_range=30,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest",
    rescale=1./255,
    validation_split=0.2)

valAug = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2)

# Preprocess images
new_folder = 'C:/Users/Varma/Desktop/web development/assets/data_n4'
folders = ['C:/Users/Varma/Desktop/web development/assets/Dataset1/Suspicious']
os.makedirs(new_folder, exist_ok=True)

for folder_path in folders:
    for filename in os.listdir(folder_path):
        if filename.endswith(".png") or filename.endswith(".jpg"):
            img_path = os.path.join(folder_path, filename)
            imag = Image.open(img_path)
            resized_image = imag.resize((224, 224))
            resized_path = os.path.join(new_folder, filename)
            resized_image.save(resized_path)

