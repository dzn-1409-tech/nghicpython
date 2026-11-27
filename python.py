# Du lieu mau: y = 2x + 1
x = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [3.0, 5.0, 7.0, 9.0, 11.0]

w = 0.0
b = 0.0
learning_rate = 0.01
epochs = 1000
n = len(x)

for epoch in range(epochs):
    # y_pred = wx + b
    y_pred = [w * xi + b for xi in x]
    error = [prediction - actual for prediction, actual in zip(y_pred, y)]

    # MSE = trung binh binh phuong sai so
    mse = sum(e**2 for e in error) / n

    # Dao ham rieng cua MSE theo w va b
    dw = (2 / n) * sum(e * xi for e, xi in zip(error, x))
    db = (2 / n) * sum(error)

    # Cap nhat tham so theo gradient descent
    w -= learning_rate * dw
    b -= learning_rate * db

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}: MSE = {mse:.4f}, w = {w:.4f}, b = {b:.4f}")

print(f"\nMo hinh cuoi cung: y = {w:.4f}x + {b:.4f}")