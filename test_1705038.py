import numpy as np
import matplotlib.pyplot as plt
import pickle
from tqdm import tqdm
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
from train_1705038 import ConvolutionalLayer, MaxPoolingLayer, FlattenLayer, FullyConnectedLayer, SoftmaxLayer, Model, ReLULayer
import sys
import os
import csv



def forward_propagation(X, model):
    # Perform forward propagation through the layers
    for layer in tqdm(model):
        X = layer.forward(X)

    X = np.argmax(X, axis=1)
    return X



def main(argv):
    ############################################### TESTING ########################################################
    #################################################################################################################

    # take path_to_folder as command line argument
    path_to_folder = argv[0]


    # load the test data
    # Read the CSV file
    df = pd.read_csv(path_to_folder + "/1705038_prediction.csv")

    # Select only the columns you need (filename and digit)
    df = df[["FileName", "Digit"]]

    data = []

    fileNameList = []

    for index, row in tqdm(df.iterrows()):
        image = Image.open(path_to_folder + "/1705038_images/" + row["FileName"])

        fileNameList.append(row["FileName"])

        # Convert the image to grayscale
        image = image.convert("L")

        # Resize the image to 28x28
        image = image.resize((28, 28))

        image = np.array(image)
        # Append the image data and label to the list
        data.append((image, row["Digit"]))

    # Convert the list to a numpy array
    data = np.array(data)

    print(f'Test Data Shape: ', data.shape)

    # Define the batch size
    batch_size = int(len(data) * 0.3)

    # Calculate the number of batches
    num_batches = 1

    # Create an empty list to store the batches
    batches = []


    # Iterate over each batch
    for i in tqdm(range(num_batches)):
        # Get the start and end indices for this batch
        start = i * batch_size
        end = (i + 1) * batch_size
        # Get the data for this batch
        batch_data = data[start:end]
        # Create the input data with shape (batch_size, 1, 28, 28)
        X = np.array([d[0] for d in batch_data]).reshape(batch_size, 1, 28, 28)
        # Create the labels with shape (batch_size, 10)
        y = np.zeros((batch_size, 10))

        for j, (_, digit) in enumerate(batch_data):
            y[j, digit] = 1
        # Append the batch to the list
        batches.append((X, y))

        # train_data = np.vstack(train_data, X)
        # train_label = np.vstack(train_label, y)

    # num_of_test_batches = int(len(batches) * 0.1)

    # print(f'Number of Test Batches: ', num_of_test_batches)

    # two numpy arrays to store the training data and labels and two numpy arrays to store the validation data and labels
    # training data and labels will have shape (num_of_train_batches, 1, 28, 28) and (num_of_train_batches, 10)

    test_data = batches[0][0]
    test_label = batches[0][1]

    # val_data = np.zeros((num_of_test_batches, batch_size, 1, 28, 28))
    # val_label = np.zeros((num_of_train_batches, batch_size, 10))

    # print(f'Training Data Shape: ', train_data.shape)
    # print(f'Training Labels Shape: ', train_label.shape)
    # print(f'Validation Data Shape: ', val_data.shape)
    # print(f'Validation Labels Shape: ', val_label.shape)


    # iterate over the batches and store the training data and labels in the numpy arrays
    # for i in range(num_of_test_batches):
    #     test_data[i] = batches[i][0]
    #     test_label[i] = batches[i][1]

    # iterate over the batches and store the validation data and labels in the numpy arrays
    # for i in range(num_of_train_batches):
    #     val_data[i] = batches[i + num_of_train_batches][0]
    #     val_label[i] = batches[i + num_of_train_batches][1]

    print(f'Testing Data Shape: ', test_data.shape)
    print(f'Testing Labels Shape: ', test_label.shape)

    # predict the labels for the test data
    # predictions = model.predict(test_data)

    # print('Predictions: ', predictions)

    # calculate the accuracy
    # accuracy = np.mean(predictions == np.argmax(test_label, axis=1))
    # print(f'Accuracy: {accuracy * 100}%')

    # load the model pickle file and predict the labels for the test data
    # sys.path.append('/home/fardin/4-2/CSE 472/Offline-4/1705038')

    with open('1705038_2_model.pkl', 'rb') as file:
        saved_layers = pickle.load(file)

    # print(f'Model: ', model)

    # print('Saved Layers: \n', saved_layers)

    # model = CNNModel(saved_layers)

    predictions = forward_propagation(test_data, saved_layers)

    # predictions = model.forward(test_data)

    # # model = Model.load(Model, file_name='1705038_model.pkl')

    # # predictions = model.predict(test_data)

    # print(predictions)

    # write in a csv file with two columns (FileName, Digit)
    with open('1705038_prediction.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['FileName', 'Digit'])
        for i in range(len(predictions)):
            writer.writerow([fileNameList[i], predictions[i]])


    


    # # calculate the accuracy
    accuracy = np.mean(predictions == np.argmax(test_label, axis=1))
    print(f'Accuracy: {accuracy * 100}%')

    # # calculate the f1 score
    # f1 = f1_score(np.argmax(test_label, axis=1), predictions, average='macro')
    # print(f'F1 Score: {f1}')


    






# main function
if __name__ == '__main__':

    print(f'Script Name: ', sys.argv[0])
    print(f'Number of Arguments: ', len(sys.argv))
    print(f'Arguments: ', str(sys.argv))

    main(sys.argv[1:])
