Iris Flower Prediction System

The Iris Flower Prediction System is a Machine Learning web application developed using Streamlit and Decision Tree Classification. The main objective of this project is to classify iris flowers into different species based on flower measurements such as sepal length, sepal width, petal length, and petal width.

This project demonstrates a complete Machine Learning workflow including data preprocessing, model training, prediction, visualization, evaluation, and deployment using Streamlit.

Project Overview

The Iris dataset is one of the most popular datasets in Machine Learning used for classification problems.

This application allows users to enter flower measurements and predict the species of the flower using a trained Decision Tree Classifier model.

The project also includes interactive visualizations and performance metrics to help users understand the dataset and model behavior.

What This Project Does
Predicts iris flower species using Machine Learning
Takes flower measurements as user input
Uses Decision Tree Classification for prediction
Displays interactive visualizations
Evaluates model performance
Provides a professional Streamlit dashboard
Dataset Information

The Iris dataset contains flower measurements from three different iris species.

Features Used
Sepal Length
Sepal Width
Petal Length
Petal Width
Target Classes
Setosa
Versicolor
Virginica

Each flower belongs to one of these three species.

Machine Learning Workflow

The project follows a complete Machine Learning pipeline.

1. Data Collection

The Iris dataset is loaded using Scikit-Learn.

The dataset contains:

Feature values
Target labels
Flower species information

This dataset is commonly used for beginner classification projects because it is simple, clean, and highly effective for demonstrating Machine Learning concepts.

2. Data Preprocessing

The dataset is converted into a Pandas DataFrame for easier handling and analysis.

The preprocessing stage includes:

Organizing feature values
Separating target labels
Preparing data for training and testing

This step ensures the dataset is ready for model training.

3. Train-Test Split

The dataset is divided into:

Training Data
Testing Data
Why Train-Test Split?
Training data is used to train the model
Testing data is used to evaluate the model on unseen data

This helps measure how accurately the model performs on new inputs.

4. Model Training

The project uses the Decision Tree Classification algorithm.

What is Decision Tree Classification?

Decision Tree is a supervised Machine Learning algorithm used for classification problems. It works by splitting data into branches based on feature conditions and making predictions through decision rules.

The model creates a tree-like structure where:

Nodes represent decisions
Branches represent conditions
Leaf nodes represent final predictions
Why Decision Tree?

Decision Tree is used because:

Easy to understand and visualize
Works well for classification problems
Requires less data preprocessing
Provides fast predictions
Helps visualize feature importance

The model is trained using the training dataset.

5. Prediction System

Users enter flower measurements through the Streamlit web interface.

The application:

Collects user input
Converts input into DataFrame format
Sends the data to the trained model
Predicts the flower species

The predicted species is displayed instantly on the screen.

6. Data Visualization

The project includes multiple visualizations for better understanding of the dataset.

Distribution Plot

Displays how feature values are distributed across the dataset.

Helps analyze:

Feature spread
Data distribution
Feature concentration
Correlation Heatmap

Shows relationships between different features using color intensity.

Helps identify:

Strong feature relationships
Weak feature relationships
Correlated measurements
Scatter Plot

Visualizes relationships between two selected features.

Helps understand:

Species clustering
Feature interaction
Data separation
7. Model Evaluation

The trained model is evaluated using multiple performance metrics.

Accuracy Score

Measures how accurately the model predicts flower species.

Confusion Matrix

Displays:

Correct predictions
Incorrect predictions
Class-wise prediction performance
Classification Report

Provides:

Precision
Recall
F1 Score

These metrics help evaluate the overall effectiveness of the classification model.

Application Pages
Prediction Page

Users enter flower measurements and predict iris flower species instantly.

Visualization Page

Displays:

Distribution plots
Correlation heatmap
Scatter plots
Model Performance Page

Shows:

Accuracy score
Confusion matrix
Classification report
Dataset Page

Displays:

Dataset preview
Dataset dimensions
Statistical summary
Technologies Used
Python
Streamlit
Pandas
NumPy
Matplotlib
Seaborn
Scikit-Learn
Features of the Project
Interactive web application
Real-time flower prediction
Professional UI design
Multiple visualizations
Beginner-friendly project structure
Fast performance using Streamlit caching
Future Improvements
Add more classification algorithms
Improve UI/UX design
Add downloadable prediction reports
Deploy on cloud platforms
Add model comparison system
Add advanced analytics visualizations
Conclusion

The Iris Flower Prediction System demonstrates how Decision Tree Classification can be used to classify flower species based on physical measurements. The project combines data preprocessing, visualization, prediction, evaluation, and deployment into a complete end-to-end Machine Learning application.

Developed By

Sneha Reddy Cheeruka
