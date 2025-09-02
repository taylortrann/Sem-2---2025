"""
Implement an MLP classifier for image classification
@author: Thanh Le
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from timeit import default_timer as timer
from tqdm import tqdm
from sklearn.neural_network import MLPClassifier  
# Please define the additional libraries here if needed

LABELS = ['Bulbasaur', 'Meowth', 'Mew', 'Pidgeot', 'Pikachu', 'Snorlax', 'Squirtle', 'Venusaur', 'Wartortle', 'Zubat']


def preprocess_image(path_to_image, img_size=150):
    """
    Read and resize an input image
    :param path_to_image: path of image file
    :param img_size: image size
    :return: image as a Numpy array
    """
    img = cv2.imread(path_to_image, cv2.IMREAD_COLOR)  # Read image in
    img = cv2.resize(img, (img_size, img_size))  # Resize image
    return np.array(img)


def extract_color_histogram(dataset, hist_size=8):
    """
    Extract colour histogram features from a dataset of images
    :param dataset: dataset of images
    :param hist_size: histogram size for each dimension
    :return: colour histograms
    """
    col_hist = []
    for img in dataset:
        hist = cv2.calcHist([img], [0, 1, 2], None, (hist_size, hist_size, hist_size), [0, 256, 0, 256, 0, 256])
        col_hist.append(cv2.normalize(hist, None, 0, 1, cv2.NORM_MINMAX).flatten())
    return np.array(col_hist)


def load_dataset(base_path='PokemonData'):
    X = []
    Y = []
    for i in range(0, len(LABELS)):
        current_size = len(X)
        for img in tqdm(os.listdir(base_path + os.sep + LABELS[i])):
            X.append(preprocess_image(base_path + os.sep + LABELS[i] + '/' + img))
            Y.append(LABELS[i])
        print(f'Loaded {len(X) - current_size} {LABELS[i]} images')
    return X, Y

# Please define your own functions here if needed

if __name__ == '__main__':
    # 1. Load dataset
    X, Y = load_dataset()

    # STEP 2. Split dataset into 70% train, 10% validation, and 20% test datasets
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42) # 80% for training, 20% for testing
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.125, random_state=42) # 70% for training, 10% for validation

    # STEP 3. Extract colour histogram features from the datasets
    x_train_hist = extract_color_histogram(x_train)
    x_val_hist = extract_color_histogram(x_val)
    x_test_hist = extract_color_histogram(x_test)

    # STEP 4. Define 9 different structures
    n_hidden_1 = 128
    n_hidden_2 = 256
    n_hidden_3 = 341

    n_hidden_options = [n_hidden_1, 
                        n_hidden_2,
                        n_hidden_3,
                        (n_hidden_1, n_hidden_1),
                        (n_hidden_2, n_hidden_2), 
                        (n_hidden_3, n_hidden_3),
                        (n_hidden_1, n_hidden_1, n_hidden_1), 
                        (n_hidden_2, n_hidden_2, n_hidden_2),
                        (n_hidden_3, n_hidden_3, n_hidden_3)]

    # STEP 5. Determine the optimal structure
    best_score = 0.0
    best_structure = None

    for test_case in tqdm(n_hidden_options):
       
       # STEP 5.1. Initialize an MLP classifier
        clf = MLPClassifier(hidden_layer_sizes=test_case, activation='relu', solver='adam', max_iter=1500,
                            random_state=1, early_stopping=False)
                
        # STEP 5.2. Fit the MLP to the training dataset
        clf.fit(x_train_hist, y_train)

        # STEP 5.3. Evaluate its performance on the validation dataset        
        y_val_pred = clf.predict(x_val_hist)
        score = accuracy_score(y_val, y_val_pred)

        print(f'Structure: {test_case}, Score: {score}')
        
        # STEP 5.4. Store the performance
        if score > best_score:
            best_score = score
            best_structure = test_case

        print(f'Best structure: {best_structure}, Best score: {best_score}')


    # STEP 6. Train an MLP classifier with the optimal structure (determined in STEP 5)
    clf = MLPClassifier(hidden_layer_sizes=best_structure, activation='relu', solver='adam', max_iter=1500,
                            random_state=1, early_stopping=False)
    clf.fit(x_train_hist, y_train)

    # STEP 7. Evaluate the MLP on the test dataset
    time = []
    for i in range(10):
        start = timer()
        y_test_pred = clf.predict(x_test_hist)
        end = timer()
        time.append((end - start) / len(x_test))
    print(f'Average inference time: {np.mean(time)} (seconds/image)')

    # STEP 8. Report the classification metrics
    accuracy = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

    print(f'Accuracy: {accuracy}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1-score: {f1}')
    
    # STEP 9. Plot the confusion matrix
    cm = ConfusionMatrixDisplay(confusion_matrix(y_test_pred, y_test), display_labels=LABELS)
    cm.plot()
    plt.show()