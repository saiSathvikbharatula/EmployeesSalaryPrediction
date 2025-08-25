#  Employee Salary Classification (Streamlit + ML)

This project predicts whether an employee earns >50K or <=50K using a Gradient Boosting Classifier.

##  Features
- Streamlit web app for interactive predictions
- Batch CSV upload support
- Model evaluation with Confusion Matrix
- Saved trained pipeline (`best_model.pkl`)

##  Files
- `app.py` – Streamlit app
- `pred.py` – Model training script
- `adult 3.csv` – Dataset
- `best_model.pkl` – Saved ML pipeline
- `confusion_matrix.png` – Model evaluation

##  How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
