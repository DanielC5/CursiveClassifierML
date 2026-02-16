# Cursive Letter Classifier

This project classifies handwritten cursive letters (a-z, uppercase and lowercase) from images using a fully connected neural network built with TensorFlow/Keras. It covers the full ML pipeline: image preprocessing, data preparation, model training, hyperparameter tuning, and inference.

## Features
- Classify cursive handwritten letters (52 classes: A-Z uppercase + a-z lowercase) from images.
- Image preprocessing pipeline using OpenCV:
  - Grayscale conversion and Gaussian blur.
  - Edge detection via Canny and line detection via Hough Transform to locate letters.
  - Focal cropping around detected letter center.
  - Resize to 200x200 and flatten to a 40,000-feature vector.
- HEIC to JPG batch conversion for raw image data.
- Two cropping strategies: one for clean letter-only images, one for images with desk backgrounds.
- Hyperparameter tuning with Keras Tuner (RandomSearch) over hidden layers, neurons, learning rate, and optimizer.
- Inference function to predict a letter from a single image.

## Project Structure
- `CursiveClassifier.ipynb`: Main notebook containing the full pipeline — data loading, preprocessing, model training, tuning, evaluation, and inference.
- `Untitled.ipynb`: Standalone inference notebook for running predictions with a trained model.
- `alphabet.pkl`: Serialized list of 52 class labels (a-z + uppercase variants).
- `column_list.pkl`: Serialized list of column names for the image dataframe (40,000 pixel features + 52 label columns).
- `dictiontemplate.pkl` / `dictiontemplate2.pkl`: Template dictionaries used to construct dataframes for training and inference.
- `pipeline.pkl`: Serialized sklearn pipeline for image processing.
- `img_4.jpg`: Sample image.

## Project Workflow

1. **Data Collection**:
   - Raw cursive letter images collected from 14 subjects (S1-S14) in HEIC format.
   - Converted to JPG using pyheif and PIL.

2. **Data Preprocessing**:
   - Images categorized into "letter-only" and "desk background" groups.
   - Letter-only images cropped using edge/line detection to find the letter center.
   - Desk background images cropped using an ROI selection before applying the same detection algorithm.
   - All images resized to 200x200, grayscaled, flattened to 40,000 pixels, and stored in a pandas DataFrame.

3. **Model Development**:
   - Built a deep fully connected neural network (input: 40,000 -> layers halving down -> 52-class softmax output).
   - Added dropout layers to combat overfitting.
   - Loss: categorical crossentropy. Metric: accuracy.

4. **Hyperparameter Tuning**:
   - Used Keras Tuner RandomSearch over number of hidden layers (0-8), neurons per layer (16-20,000), learning rate (1e-4 to 1e-2), and optimizer (SGD vs Adam).
   - Selected best model from tuning results and continued training.

5. **Inference**:
   - Load the saved `.keras` model.
   - Preprocess an input image (crop, resize, flatten).
   - Predict the letter class from the 52-class output.

## Limitations
- Small dataset with only ~14 subjects led to poor generalization.
- Variability in handwriting styles, letter thickness, rotation, and image backgrounds reduced performance.
- Cropping algorithm produces variable results depending on image quality.
- Train/test split by subject folder may introduce bias if writing styles differ significantly between subjects.

## Setup Instructions
1. Clone this repository.
2. Install required dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn tensorflow opencv-python pillow pyheif keras-tuner scikit-learn joblib
   ```
3. Place image data in a `data/` directory following the expected folder structure (`data/datatemp/S1jpg/`, etc.).
4. Run `CursiveClassifier.ipynb` to train the model.
5. Use the inference function or `Untitled.ipynb` to predict letters from new images.

## Usage
Run inference on a single image:
```python
print(infrence("path/to/your/image.jpg"))
```
This will preprocess the image and return the predicted letter.

## Requirements
- Python 3.x
- TensorFlow / Keras
- OpenCV (cv2)
- NumPy
- pandas
- matplotlib
- scikit-learn
- Keras Tuner
- PIL / Pillow
- pyheif
