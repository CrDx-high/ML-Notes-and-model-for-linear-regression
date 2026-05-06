import torch
import matplotlib.pyplot as plt
from torch import nn


# Creating known parameters
weight = 0.7
bias = 0.3
start = 0
end = 1
step = 0.02

X = torch.arange(start, end, step).unsqueeze(dim=1)
Y = weight * X + bias


# Creating data splits
train_data = int(0.8 * len(X))
X_train, Y_train = X[:train_data], Y[:train_data]
X_test, Y_test = X[train_data:], Y[train_data:]


def plot_prediction(train_data=X_train, train_label=Y_train,
                    test_data=X_test, test_label=Y_test, predictions=None):
    plt.figure(figsize=(10, 7))
    plt.scatter(train_data, train_label, c="b", s=4, label="training data")
    plt.scatter(test_data, test_label, c="g", s=4, label="testing data")
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=4, label="predictions")
plot_prediction()


# Creating a linear regression class model
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Initializing module parameters
        self.weights = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

    # Defining forward method for computation
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x is the input data
        return self.weights * x + self.bias  # this is the linear regression model


# Creating an instance of the model
model_0 = LinearRegressionModel()
list(model_0.parameters())
model_0.state_dict()


# now we are gonna make predictions
print(X_test)
with torch.inference_mode():
    y_preds = model_0(X_test)
print(y_preds)
plot_prediction(predictions=y_preds)
plt.grid()
# what inference mode does is that it stops taking gradients therefore making it a faster choice while dealing with larger datasets we can attain similar results by using torch.nograd()


list(model_0.state_dict())


# setting up a loss function
loss_fn = nn.L1Loss()

# setting up an optimizer(stochastic gradient descent)
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)


torch.manual_seed(42)
# an epoch is one loop through data (parameters set by the user are called hyperparameters)
epochs = 200

# 0. Loop through the data
for epoch in range(epochs):
    # Set the model to training mode
    model_0.train()

    # 1. Forward pass
    y_pred = model_0(X_train)

    # 2. Calculating the loss
    loss = loss_fn(y_pred, Y_train)
    print(f"loss: {loss}")

    # 3. Optimizer zero grad
    optimizer.zero_grad()

    # 4. Perform backpropogation with respect to the paramters of the model
    loss.backward()

    # 5. Step the optimizer (perform gradient descent)
    optimizer.step()

    model_0.eval()  # turns off gradient tracking


model_0.state_dict()


with torch.inference_mode():
    y_preds_new = model_0(X_test)
plot_prediction(predictions=y_preds_new)