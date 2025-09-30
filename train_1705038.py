import numpy as np
import matplotlib.pyplot as plt
import pickle
from tqdm import tqdm
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score


class ConvolutionalLayer:
    def __init__(self, filter_size, num_filters, stride, zero_padding):
        self.filter_size = filter_size
        self.num_filters = num_filters
        self.stride = stride
        self.zero_padding = zero_padding

    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        self.num_channels = input.shape[1]
        self.height = input.shape[2]
        self.width = input.shape[3]

        self.output = np.zeros((self.batch_size, self.num_filters, int((self.height - self.filter_size + 2 * self.zero_padding) / self.stride + 1), int((self.width - self.filter_size + 2 * self.zero_padding) / self.stride + 1)))
        self.filters = np.random.randn(self.num_filters, self.num_channels, self.filter_size, self.filter_size) * 0.01

        # xaiver initialization of the filters
        # self.filters = np.random.randn(self.num_filters, self.num_channels, self.filter_size, self.filter_size) * np.sqrt(2 / (self.num_channels * self.filter_size * self.filter_size))


        for i in range(self.batch_size):
            for j in range(self.num_filters):
                for k in range(int((self.height - self.filter_size + 2 * self.zero_padding) / self.stride + 1)):
                    for l in range(int((self.width - self.filter_size + 2 * self.zero_padding) / self.stride + 1)):
                        self.output[i, j, k, l] = np.sum(self.input[i, :, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size] * self.filters[j, :, :, :])

        return self.output

    def backward(self, error):
        self.error = error
        self.filters_error = np.zeros(self.filters.shape)  # dL/dW
        self.input_error = np.zeros(self.input.shape)   # dL/dX

        for i in range(self.batch_size):
            for j in range(self.num_filters):
                for k in range(int((self.height - self.filter_size + 2 * self.zero_padding) / self.stride + 1)):
                    for l in range(int((self.width - self.filter_size + 2 * self.zero_padding) / self.stride + 1)):
                        self.filters_error[j, :, :, :] += self.input[i, :, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size] * self.error[i, j, k, l]
                        self.input_error[i, :, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size] += self.filters[j, :, :, :] * self.error[i, j, k, l]

        return self.input_error

    def update(self, learning_rate):
        self.filters -= learning_rate * self.filters_error



class ReLULayer:
    def __init__(self):
        pass

    def forward(self, input):
        self.input = input
        self.output = np.maximum(input, 0)
        return self.output

    def backward(self, error):
        self.error = error
        self.input_error = self.error * (self.input > 0)
        return self.input_error

    def update(self, learning_rate):
        pass


class MaxPoolingLayer:
    def __init__(self, filter_size, stride):
        self.filter_size = filter_size
        self.stride = stride

    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        self.num_channels = input.shape[1]
        self.height = input.shape[2]
        self.width = input.shape[3]

        self.output = np.zeros((self.batch_size, self.num_channels, int((self.height - self.filter_size) / self.stride + 1), int((self.width - self.filter_size) / self.stride + 1)))

        for i in range(self.batch_size):
            for j in range(self.num_channels):
                for k in range(int((self.height - self.filter_size) / self.stride + 1)):
                    for l in range(int((self.width - self.filter_size) / self.stride + 1)):
                        self.output[i, j, k, l] = np.max(self.input[i, j, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size])

        return self.output

    def backward(self, error):
        self.error = error
        self.input_error = np.zeros(self.input.shape)

        for i in range(self.batch_size):
            for j in range(self.num_channels):
                for k in range(int((self.height - self.filter_size) / self.stride + 1)):
                    for l in range(int((self.width - self.filter_size) / self.stride + 1)):
                        self.input_error[i, j, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size] = (self.input[i, j, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size] == np.max(self.input[i, j, k * self.stride : k * self.stride + self.filter_size, l * self.stride : l * self.stride + self.filter_size])) * self.error[i, j, k, l]

        return self.input_error

    def update(self, learning_rate):
        pass


class FullyConnectedLayer:
    def __init__(self, num_inputs, num_outputs):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        # self.weights = np.random.randn(self.num_inputs, self.num_outputs) * 0.01
        self.bias = np.zeros((1, self.num_outputs))

        # xavier initialization
        self.weights = np.random.randn(self.num_inputs, self.num_outputs) * np.sqrt(2 / (self.num_inputs + self.num_outputs))

    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        self.input = input.reshape(self.batch_size, -1)
        self.output = np.dot(self.input, self.weights) + self.bias
        return self.output

    def backward(self, error):
        self.error = error
        self.input_error = np.dot(self.error, self.weights.T)
        self.weights_error = np.dot(self.input.T, self.error)
        self.bias_error = np.sum(self.error, axis=0, keepdims=True)
        return self.input_error

    def update(self, learning_rate):
        self.weights -= learning_rate * self.weights_error
        self.bias -= learning_rate * self.bias_error

class SoftmaxLayer:
    def __init__(self):
        pass

    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        self.output = np.exp(self.input) / np.sum(np.exp(self.input), axis=1, keepdims=True)

        return self.output

    def backward(self, error):
        self.error = error
        self.input_error = self.output * (self.error - np.sum(self.error * self.output, axis=1, keepdims=True))
        return self.input_error

    def update(self, learning_rate):
        pass


class FlattenLayer:
    def __init__(self):
        pass

    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        self.output = self.input.reshape(self.batch_size, -1)
        return self.output

    def backward(self, error):
        self.error = error
        self.input_error = self.error.reshape(self.input.shape)
        return self.input_error

    def update(self, learning_rate):
        pass


# model class

class Model:
    def __init__(self):
        self.layers = []

    # def __init__(self, layers):
    #     self.layers = layers

    def add(self, layer):
        self.layers.append(layer)

    def forward(self, input):
        self.output = input
        for layer in self.layers:
            self.output = layer.forward(self.output)
            # print(layer.__class__.__name__, self.output.shape)
        return self.output

    def backward(self, error):
        self.error = error
        for layer in reversed(self.layers):
            self.error = layer.backward(self.error)
        return self.error

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)

    def train(self, train_data, train_labels, validation_data, validation_labels, num_epochs, learning_rate, batch_size):

        # train data has shape (1576, 10, 1, 28, 28)
        # train labels has shape (1576, 10)
        # validation data has shape (1576, 10, 1, 28, 28)
        # validation labels has shape (1576, 10)

        self.train_data = train_data
        self.train_labels = train_labels
        self.validation_data = validation_data
        self.validation_labels = validation_labels
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size

        # self.num_batches = int(self.train_data.shape[0] / self.batch_size)

        self.num_batches = self.train_data.shape[0]


        print(f'Number of batches: {self.num_batches}')

        self.train_losses = []
        self.train_accuracies = []
        self.validation_accuracies = []

        for epoch in range(self.num_epochs):
            self.train_loss = 0
            self.train_accuracy = 0
            self.validation_accuracy = 0

            for batch in tqdm(range(self.num_batches)):
                
                # print(f'****************Batch: {batch} ***********************')

                self.batch_start = batch * self.batch_size
                self.batch_end = (batch + 1) * self.batch_size

                # print(f'Shape of train data: {self.train_data.shape}')
                # print(f'Shape of train data: {self.train_data[batch].shape}')
                # print(f'Shape of train data: {self.train_data[batch].shape}')


                self.output = self.forward(self.train_data[batch])
                
                # calculate loss using cross entropy
                self.train_loss += self.cross_entropy_loss(self.output, self.train_labels[batch])


                # print(f'Train loss: {self.train_loss}')

                self.train_accuracy += self.test(self.train_data[batch], self.train_labels[batch])
                self.backward(self.output - self.train_labels[batch])
                self.update(self.learning_rate)

            self.train_loss /= self.num_batches
            self.train_accuracy /= self.num_batches

            for batch in tqdm(range(self.num_batches)):
                self.batch_start = batch * self.batch_size
                self.batch_end = (batch + 1) * self.batch_size
                self.validation_accuracy += self.test(self.validation_data[batch], self.validation_labels[batch])

            # self.validation_accuracy = self.test(self.validation_data, self.validation_labels)

            self.train_losses.append(self.train_loss)
            self.train_accuracies.append(self.train_accuracy)
            self.validation_accuracies.append(self.validation_accuracy)

            # f1 score
            # self.f1_score = f1_score(self.validation_labels, self.predictions, average='macro')

            print(f'Epoch {epoch + 1}/{self.num_epochs}, Train Loss: {self.train_loss:.4f}, Train Accuracy: {self.train_accuracy:.4f}, Validation Accuracy: {self.validation_accuracy:.4f}')

    def test(self, input, target):
        self.output = self.forward(input)
        self.predictions = np.argmax(self.output, axis=1)
        self.accuracy = np.mean(self.predictions == np.argmax(target, axis=1))
        return self.accuracy

    def save(self, file_name):
        with open(file_name, 'wb') as f:
            pickle.dump(self.layers, f)

    def load(self, file_name):
        with open(file_name, 'rb') as f:
            self.layers = pickle.load(f)


    # cross entropy loss function
    def cross_entropy_loss(self, output, target):
        return -np.sum(target * np.log(output + 1e-8))

    def predict(self, input):
        self.output = self.forward(input)
        self.predictions = np.argmax(self.output, axis=1)

        print(f'Predictions Shape: {self.predictions.shape}')

        return self.predictions




# main function
if __name__ == '__main__':

    input = np.random.randn(10, 1, 28, 28)

    model = Model()
    model.add(ConvolutionalLayer(3, 32, 1, 0))
    model.add(ReLULayer())
    model.add(MaxPoolingLayer(2, 2))

    model.add(ConvolutionalLayer(3, 32, 1, 0))
    model.add(ReLULayer())
    model.add(MaxPoolingLayer(2, 2))

    model.add(FlattenLayer())

    # get the output shape of the flatten layer
    flatten_fw_output = model.forward(input)

    model.add(FullyConnectedLayer(flatten_fw_output.shape[1], 64))
    model.add(FullyConnectedLayer(64, 10))

    model.add(SoftmaxLayer())


    ############################################### TRAINING ########################################################
    #################################################################################################################


    df = pd.read_csv("training-a.csv")
    df = df[["filename", "digit"]]

    data = []


    for index, row in tqdm(df.iterrows()):

        image = Image.open("training-a/" + row["filename"])

        # Convert the image to grayscale
        image = image.convert("L")

        # Resize the image to 28x28
        image = image.resize((28, 28))

        # Convert the image to a numpy array
        image = np.array(image)

        # Append the image data and label to the list
        data.append((image, row["digit"]))

    data = np.array(data)

    batch_size = 10

    num_batches = len(data) // batch_size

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

    num_of_train_batches = int(len(batches) * 0.05)

    print(f'Number of Training Batches: ', num_of_train_batches)

    # two numpy arrays to store the training data and labels and two numpy arrays to store the validation data and labels
    # training data and labels will have shape (num_of_train_batches, 1, 28, 28) and (num_of_train_batches, 10)

    train_data = np.zeros((num_of_train_batches, batch_size, 1, 28, 28))
    train_label = np.zeros((num_of_train_batches, batch_size, 10))

    val_data = np.zeros((num_of_train_batches, batch_size, 1, 28, 28))
    val_label = np.zeros((num_of_train_batches, batch_size, 10))

    # print(f'Training Data Shape: ', train_data.shape)
    # print(f'Training Labels Shape: ', train_label.shape)
    # print(f'Validation Data Shape: ', val_data.shape)
    # print(f'Validation Labels Shape: ', val_label.shape)


    # iterate over the batches and store the training data and labels in the numpy arrays
    for i in range(num_of_train_batches):
        train_data[i] = batches[i][0]
        train_label[i] = batches[i][1]

    # iterate over the batches and store the validation data and labels in the numpy arrays
    for i in range(num_of_train_batches):
        val_data[i] = batches[i + num_of_train_batches][0]
        val_label[i] = batches[i + num_of_train_batches][1]

    print(f'Training Data Shape: ', train_data.shape)
    print(f'Training Labels Shape: ', train_label.shape)
    print(f'Validation Data Shape: ', val_data.shape)
    print(f'Validation Labels Shape: ', val_label.shape)

    # train the model
    model.train(train_data, train_label, val_data, val_label, 10, 0.01, 10)

    # save the model
    model.save("1705038_2_model.pkl")

    ############################################### TRAINING ########################################################
    #################################################################################################################

