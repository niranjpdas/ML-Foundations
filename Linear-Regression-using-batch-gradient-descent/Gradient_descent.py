import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:

    
    def __init__(self):
        self.weights = None
        self.bias = None
       
    def fit(self,x,y,learning_rate=0.05,epoch=1000):

        y = y.reshape(-1,1)

        n_samples,n_features = x.shape

        self.weights = np.zeros((n_features,1))
        self.bias = 0
        costs = []

        for i in range(epoch):

            y_predict = np.dot(x,self.weights) + self.bias

            cost = (1/n_samples)*np.sum((y_predict - y)**2)
            costs.append(cost)

            if i % 100 == 0:
                print(f"The cost at iteration {i} is: {cost}")

            d_w = (2/n_samples)*np.dot(x.T,(y_predict - y))
            d_b = (2/n_samples)*np.sum(y_predict - y)

            self.weights -= learning_rate*d_w
            self.bias -= learning_rate*d_b
            

        return self.weights,self.bias,costs
   
    def predict(self,X):
        return np.dot(X,self.weights) + self.bias
    
    def plot_cost(self, costs):
        plt.plot(costs)
        plt.xlabel("Iterations")
        plt.ylabel("Cost")
        plt.title("Gradient Descent Convergence")
        plt.show()