# Decision Trees & Random Forests 

# Overview

This task focuses on understanding and working with tree-based machine learning models, specifically Decision Trees and Random Forests. The goal was to load a dataset, explore it briefly, train both models, evaluate their performance, tune important parameters, and interpret the results.

For this exercise, I worked inside Jupyter Notebook (VS Code) so I could experiment with each step interactively and visualize the model behaviour clearly.

# Dataset Used

I used a heart-disease-related dataset (commonly known as "Heart Disease Dataset").
It contains multiple clinical features such as age, cholesterol level, chest-pain type, resting blood pressure, etc., along with a target column indicating whether a person is likely to have heart disease.

After loading the dataset, I performed:

1. A quick .info() check to understand the data types

2. .describe() to view the numerical summary

3. Checked for missing values

4. Looked at the target distribution to make sure it's not heavily imbalanced

This gave a clear idea of how clean the dataset was and how to prepare it for modeling.

# Preprocessing

The preprocessing was simple because the dataset was clean. The main steps included:

1. Dropping any rows with missing values

2. Handling categorical columns using one-hot encoding

3. Separating features (X) and the target (y)

4. Splitting the data into train and test sets using train_test_split

5. Tree-based models generally do not require scaling, so I didn’t apply StandardScaler or similar transformations.


# Decision Tree Classifier

I started with a basic Decision Tree Classifier to understand how the data splits happen and how well the model performs without tuning.

Steps included:

1. Training a default decision tree

2. Predicting on the test set

3. Checking accuracy, classification report, and confusion matrix

4. Visualizing the tree structure using plot_tree()

This helped me clearly see the model’s tendency to overfit when depth is not controlled.


# Controlling Overfitting

To study overfitting, I trained multiple trees with different max_depth values.
I plotted training vs testing accuracy across depths from 1 to 20.

The plot immediately showed:

1. Very small depth = underfitting

2. Very large depth = overfitting

3. A middle-range depth gave the best balance

This visual made the concept of model complexity extremely clear.


# Hyperparameter Tuning

To find a more reliable depth value, I used GridSearchCV with 5-fold cross-validation.

The grid search tested different max_depth values and returned:

The best depth

The cross-validated accuracy for that depth

This tuned Decision Tree performed more consistently than the default one.


# Random Forest Classifier

After experimenting with a single tree, I moved on to Random Forest, which is an ensemble of many trees.

I trained a Random Forest with:

1. 200 trees (n_estimators=200)

2. Default settings for other parameters

Random Forest gave noticeably more stable performance and reduced overfitting, which is expected since ensemble methods average multiple models.

I also checked:

1. Accuracy on the test set

2. Cross-validation accuracy

3. Feature importances, which helped highlight which variables had the most influence on predictions

This part gave a better understanding of why Random Forest usually performs better than a single tree.


# Saving Models

After both models performed reliably, I saved them using joblib so they can be reused later without retraining:

joblib.dump(dt, "decision_tree_model.joblib")
joblib.dump(rf, "random_forest_model.joblib")


This makes deployment or further experimentation easier.


# Conclusion

This task helped me understand how tree-based models work internally and how different parameters affect their behaviour. The hands-on approach made concepts like entropy, information gain, overfitting, bagging, and feature importance much clearer.


# Outputs

Task 5 - Decision Trees & Random Forests
Dataset: dataset/heart.csv
Target column: target

Decision Tree test accuracy: 0.9883
Random Forest test accuracy: 1.0000
Decision Tree CV (5-fold) mean: 0.9980
Random Forest CV (5-fold) mean: 0.9961


