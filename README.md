# News article classification with TF-IDF and a linear SVM

[Open the notebook](FAKE_NEWS_DETECTION_USING_MACHINE_LEARNING.ipynb)

The notebook uses article text to predict the labels in two source files. It learns up to 5,000 TF-IDF features from the training split and fits a scikit-learn `LinearSVC`.

## Run in Google Colab

1. Mount Google Drive and set `data_path` to a writable folder containing `fake.csv` (label 0) and `true.csv` (label 1). Both files should contain `title`, `text`, `subject` and `date`.
2. Use a runtime with pandas, NumPy, scikit-learn, Matplotlib, seaborn and joblib. Execute the cells in order.
3. The last ten rows of each file are reserved for manual checks. The remaining articles are split 75/25 for training and testing with random state 42.
4. Inspect the accuracy, classification report and confusion matrix. Use the prediction function to try a new article.

## Saved files

The notebook writes `manual_testing.csv`, `svm_model.pkl` and `tfidf_vectorizer.pkl` into `data_path`. Keep the fitted vectorizer and classifier together and apply the same cleaning steps when predicting new text.

The labels reflect the training data. A prediction alone cannot verify a factual claim. Check for duplicate stories and source overlap before interpreting test scores.
