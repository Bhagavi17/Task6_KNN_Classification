# Task 6 - K-Nearest Neighbors (KNN) Classification

## Objective
Implement KNN algorithm using scikit-learn to classify a dataset and visualize decision boundaries.

## Dataset
Iris dataset from sklearn or CSV format.

## Steps to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the model:
   ```bash
   python src/knn_classification.py --data data/iris.csv --target species --k 5
   ```

## Outputs
- Confusion matrix plot (`outputs/confusion_matrix.png`)
- Decision boundaries plot (`outputs/decision_boundaries.png`)
- Model accuracy in terminal & saved to `metrics.txt`

## Author
Bhagavi Bisen
