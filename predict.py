

import joblib
import numpy as np
import pandas as pd 


print("Loading models and scaler from disk...")
try:
    svm_model = joblib.load('svm_model.joblib')
    lr_model = joblib.load('lr_model.joblib') 
    scaler = joblib.load('scaler.joblib')
    print("All models and scaler loaded successfully.")
except FileNotFoundError as e:
    print(f"Error: A model file was not found. ({e})")
    print("Please run main.py first to train and save the models.")
    exit()





customer_A_data = [[6000, 200, 25]] 
customer_B_data = [[50, 3, 1]]      


feature_names = ['TotalSpending', 'UniqueItems', 'TotalTransactions']
customer_A_df = pd.DataFrame(customer_A_data, columns=feature_names)
customer_B_df = pd.DataFrame(customer_B_data, columns=feature_names)



print("\nScaling new customer data...")
customer_A_scaled = scaler.transform(customer_A_df)
customer_B_scaled = scaler.transform(customer_B_df)



print("Making predictions...")


prediction_A_svm = svm_model.predict(customer_A_scaled)
prediction_B_svm = svm_model.predict(customer_B_scaled)


prediction_A_lr = lr_model.predict(customer_A_scaled)
proba_A_lr = lr_model.predict_proba(customer_A_scaled) 

prediction_B_lr = lr_model.predict(customer_B_scaled)
proba_B_lr = lr_model.predict_proba(customer_B_scaled) 



def interpret_prediction(prediction):
    """Helper function to convert 0/1 to a human-readable label."""
    if prediction[0] == 1:
        return "HIGH SPENDER"
    else:
        return "REGULAR SPENDER"

print("\n" + "="*40)
print("--- Prediction Results for Customer A ---")
print(f"    (Data: Spending=${customer_A_data[0][0]}, Unique Items={customer_A_data[0][1]})")
print(f"\nSVM Model Prediction: \t\t{interpret_prediction(prediction_A_svm)}")
print(f"Logistic Regression Prediction: \t{interpret_prediction(prediction_A_lr)}")


high_spender_prob_A = proba_A_lr[0][1] * 100 
print(f"LR Model's Confidence (Probability): {high_spender_prob_A:.2f}% chance of being a High Spender.")

print("\n" + "="*40)
print("--- Prediction Results for Customer B ---")
print(f"    (Data: Spending=${customer_B_data[0][0]}, Unique Items={customer_B_data[0][1]})")
print(f"\nSVM Model Prediction: \t\t{interpret_prediction(prediction_B_svm)}")
print(f"Logistic Regression Prediction: \t{interpret_prediction(prediction_B_lr)}")


high_spender_prob_B = proba_B_lr[0][1] * 100 
print(f"LR Model's Confidence (Probability): {high_spender_prob_B:.2f}% chance of being a High Spender.")
print("="*40)