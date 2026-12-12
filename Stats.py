print("MATH AND STATISTICS FOR ML")

import numpy as np
import statistics

# PART-1: Linear Regression
X = np.array([
    [1.0, 2],
    [1.5, 3],
    [2.0, 3],
    [2.5, 4]
])

y_actual = np.array([2.0, 3.0, 3.8, 5.0])

print("Dataset shape: ", X.shape)

weights = np.array([1.5, 0.2])
house_1 = X[0] # Vector: [1.0, 2]

prediction = np.dot(house_1, weights)
print(f"Prediction price for House 1: {prediction * 100}k (Actual: {y_actual[0]})")

print("--- PART 2: STATISTICS ---")

sq_ft = X[:, 0] # Grabe the first column
print("Average sq ft (in 1000s):", np.mean(sq_ft))
print("Spread (Std dev) of sq_ft", round(np.std(sq_ft), 2))

# MEAN (The sum of all the values divide by total number of values)
prices = np.array([2.0, 3.0, 3.8, 5.0])
print("Mean price: ", np.mean(prices))

prices_with_outliers = np.array([2.0, 3.0, 3.8, 5.0, 50.0])
print("Mean with outliers: ", np.mean(prices_with_outliers))

# Median (The Middle value of the list/array once you sort them from smallest to largest (ascending))

prices_with_outliers = np.array([2.0, 3.0, 3.8, 5.0, 50.0])


print("Mean with outliers: ", np.mean(prices_with_outliers))
print("Median (stays realistic)", np.median(prices_with_outliers))

# With even numbers
median_array = np.array([10, 30, 20, 50, 40, 70, 30])
print("Median with even numbers", np.median(median_array))

# MODE: The number appears in the dataset most frequently
print(f"Mode: {statistics.mode(median_array)}")

# STANDARD DEVIATION: It measures how spread out your numbers are from the mean (average)
player_a = np.array([48, 50, 52])
player_b = np.array([0, 50, 100])

print('************************************************')
print("Player A => Mean: ", np.mean(player_a), '| standard Deviation: ', round(np.std(player_a), 2))

