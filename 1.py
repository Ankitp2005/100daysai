import numpy as np
import matplotlib.pyplot as plt
#dataset
x = np.array([1,2,3,4])
y = np.array([3,5,7,9])

#intialize weight and bias
w = 0
b = 0

learning_rate = 0.01

#training loop
for i in range(1000):
    y_pred = w*x + b
    loss = ((y_pred - y)**2).mean()

    #gradiaents
    dw = (2*(y_pred - y)*x).mean()
    db = (2*(y_pred - y)).mean()

    #update weights
    w = w - learning_rate*dw
    b = b - learning_rate*db
print("weight:",w)
print("bias:", b)    

#plotting prediction v/s real values
plt.title('prediction v/s real values')
plt.scatter(y_pred, y)
plt.xlabel('prediction')
plt.ylabel('real values')
plt.show()