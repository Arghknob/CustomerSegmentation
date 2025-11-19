

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import time
import sys
import joblib


def type_print(text, speed=0.03):
    """Prints text to the console with a typewriter effect."""
    for character in text:
        sys.stdout.write(character)
        sys.stdout.flush()
        time.sleep(speed)
    sys.stdout.write('\n')
    sys.stdout.flush()


def save_report_as_image(report_str, model_name, filename):
    """Saves a classification report string as a PNG image."""
    plt.figure(figsize=(8, 4)) 
    plt.axis('off') 
    plt.text(0.5, 0.5, report_str, 
             ha='center', 
             va='center', 
             fontsize=12, 
             fontfamily='monospace') 
    plt.title(f'{model_name} - Evaluation Metrics', fontsize=16, y=0.9)
    plt.tight_layout()
    plt.savefig(filename, dpi=300) 
    plt.close() 


sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)


type_print("--- Loading Data ---")
df = pd.read_csv('OnlineRetail.csv', encoding='unicode_escape')
type_print("Data loaded successfully.")


type_print("\n--- Starting Data Cleaning ---")
df.dropna(axis=0, subset=['CustomerID'], inplace=True)
df = df[~df['InvoiceNo'].str.contains('C', na=False)]
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]
df['CustomerID'] = df['CustomerID'].astype('int')
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
type_print("Data Cleaning Complete.")


type_print("\n--- Generating Exploratory Visualizations (this may take a moment) ---")

plt.figure(); top_products = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10); sns.barplot(x=top_products.values, y=top_products.index, palette="viridis", orient='h', hue=top_products.index, legend=False); plt.title('Top 10 Selling Products'); plt.xlabel('Total Quantity Sold'); plt.ylabel('Product Description'); plt.tight_layout(); plt.savefig('top_10_products.png'); type_print("Saved 'top_10_products.png'")
plt.figure(); top_countries = df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10); sns.barplot(x=top_countries.values, y=top_countries.index, palette="plasma", orient='h', hue=top_countries.index, legend=False); plt.title('Top 10 Countries by Sales Revenue'); plt.xlabel('Total Sales Revenue'); plt.ylabel('Country'); plt.tight_layout(); plt.savefig('top_10_countries.png'); type_print("Saved 'top_10_countries.png'")
plt.figure(); monthly_sales = df.set_index('InvoiceDate')['TotalPrice'].resample('ME').sum(); monthly_sales.plot(kind='line', marker='o'); plt.title('Total Monthly Sales Revenue Over Time'); plt.xlabel('Month'); plt.ylabel('Total Sales Revenue'); plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.savefig('sales_over_time.png'); type_print("Saved 'sales_over_time.png'")


type_print("\n--- Preparing Data for Association Rules ---")
basket_fr = (df[df['Country'] == "France"].groupby(['InvoiceNo', 'Description'])['Quantity'].sum().unstack().reset_index().fillna(0).set_index('InvoiceNo'))
def encode_units(x):
    if x <= 0: return 0
    if x >= 1: return 1
basket_sets_fr = basket_fr.map(encode_units).astype(bool)
basket_sets_fr.drop('POSTAGE', inplace=True, axis=1)
while True:
    min_support_threshold = 0
    try:
        prompt = "Enter the minimum support threshold (a value between 0 and 1, e.g., 0.07): "
        for char in prompt: sys.stdout.write(char); sys.stdout.flush(); time.sleep(0.01)
        user_input = input()
        min_support_threshold = float(user_input)
        if not (0 < min_support_threshold < 1): type_print("Error: Please enter a value strictly between 0 and 1.", speed=0.01); continue
    except ValueError: type_print("Error: Invalid input. Please enter a number.", speed=0.01); continue
    type_print(f"\n--- Generating Association Rules with a support threshold of {min_support_threshold} ---")
    frequent_itemsets_fr = apriori(basket_sets_fr, min_support=min_support_threshold, use_colnames=True)
    if frequent_itemsets_fr.empty: type_print("\nNo frequent itemsets found for this support threshold. It is too high.\nPlease try a lower value (e.g., 0.05).", speed=0.01)
    else: type_print("Success! Frequent itemsets found.", speed=0.01); break
rules_fr = association_rules(frequent_itemsets_fr, metric="lift", min_threshold=1).sort_values(['confidence', 'lift'], ascending=[False, False])
if rules_fr.empty:
    type_print("\nFrequent items were found, but no rules met the significance threshold of lift > 1.")
    plt.figure(); plt.title('No Significant Association Rules Found (Lift > 1)'); plt.xlabel('Support'); plt.ylabel('Confidence'); plt.tight_layout(); plt.savefig('association_rules_scatter.png'); type_print("\nSaved an empty 'association_rules_scatter.png'.")
else:
    type_print("\n--- Top Association Rules Discovered ---")
    clean_rules = rules_fr[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    print(clean_rules.head(10).to_string())
    plt.figure(); sns.scatterplot(x=rules_fr['support'], y=rules_fr['confidence'], size=rules_fr['lift'], hue=rules_fr['lift'], palette='mako'); plt.title('Association Rules: Support vs. Confidence (Size/Color by Lift)'); plt.xlabel('Support'); plt.ylabel('Confidence'); plt.legend(title='Lift'); plt.tight_layout(); plt.savefig('association_rules_scatter.png'); type_print("\nSaved 'association_rules_scatter.png'")


type_print("\n--- Preparing Data for SVM Classification ---")
customer_df = df.groupby('CustomerID').agg(TotalSpending=('TotalPrice', 'sum'), UniqueItems=('StockCode', 'nunique'), TotalTransactions=('InvoiceNo', 'nunique')).reset_index()
spending_quartile = customer_df['TotalSpending'].quantile(0.75)
customer_df['IsHighSpender'] = np.where(customer_df['TotalSpending'] >= spending_quartile, 1, 0)
plt.figure(); sns.histplot(customer_df['TotalSpending'], bins=50, kde=True); plt.title('Distribution of Total Spending per Customer'); plt.xlabel('Total Spending'); plt.ylabel('Number of Customers'); plt.xlim(0, 10000); plt.tight_layout(); plt.savefig('customer_spending_distribution.png'); type_print("Saved 'customer_spending_distribution.png'")
type_print("\n--- Visualizing Customer Segments ---")
plt.figure(); sns.scatterplot(data=customer_df, x='TotalSpending', y='UniqueItems', hue='IsHighSpender', style='IsHighSpender', palette='coolwarm'); plt.title('Customer Segments: Total Spending vs. Unique Items Purchased'); plt.xlabel('Total Spending'); plt.ylabel('Number of Unique Items'); plt.legend(title='Customer Group', labels=['Regular Spender', 'High Spender']); plt.tight_layout(); plt.savefig('customer_segments.png'); type_print("Saved 'customer_segments.png'")
type_print("\n--- Splitting and Scaling Data ---")
X = customer_df[['TotalSpending', 'UniqueItems', 'TotalTransactions']]; y = customer_df['IsHighSpender']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler(); X_train_scaled = scaler.fit_transform(X_train); X_test_scaled = scaler.transform(X_test)
type_print("Data has been partitioned and scaled for modeling.")
type_print("\n--- Training Models ---")
svm_model = SVC(kernel='linear', random_state=42); svm_model.fit(X_train_scaled, y_train); type_print("SVM Model Trained.")
lr_model = LogisticRegression(random_state=42); lr_model.fit(X_train_scaled, y_train); type_print("Logistic Regression Model Trained.")
type_print("\n--- Saving Model Artifacts to Disk ---")
joblib.dump(svm_model, 'svm_model.joblib'); type_print("Saved SVM model to svm_model.joblib")
joblib.dump(lr_model, 'lr_model.joblib'); type_print("Saved Logistic Regression model to lr_model.joblib")
joblib.dump(scaler, 'scaler.joblib'); type_print("Saved data scaler to scaler.joblib")


type_print("\n--- Evaluating SVM Model ---")
y_pred_svm = svm_model.predict(X_test_scaled)
report_svm_str = classification_report(y_test, y_pred_svm)
type_print("\nClassification Report (SVM):")
type_print(report_svm_str, speed=0.01)

save_report_as_image(report_svm_str, "SVM Model", "svm_eval.png")
type_print("Saved SVM evaluation report to svm_eval.png")

plt.figure(); cm_svm = confusion_matrix(y_test, y_pred_svm); sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted Regular', 'Predicted High'], yticklabels=['Actual Regular', 'Actual High']); plt.title('Confusion Matrix - SVM Model'); plt.ylabel('Actual Label'); plt.xlabel('Predicted Label'); plt.tight_layout(); plt.savefig('svm_confusion_matrix.png'); type_print("\nSaved 'svm_confusion_matrix.png'")

type_print("\n--- Evaluating Logistic Regression Model ---")
y_pred_lr = lr_model.predict(X_test_scaled)
report_lr_str = classification_report(y_test, y_pred_lr)
type_print("\nClassification Report (Logistic Regression):")
type_print(report_lr_str, speed=0.01)

save_report_as_image(report_lr_str, "Logistic Regression Model", "lr_eval.png")
type_print("Saved LR evaluation report to lr_eval.png")

plt.figure(); cm_lr = confusion_matrix(y_test, y_pred_lr); sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Greens', xticklabels=['Predicted Regular', 'Predicted High'], yticklabels=['Actual Regular', 'Actual High']); plt.title('Confusion Matrix - Logistic Regression Model'); plt.ylabel('Actual Label'); plt.xlabel('Predicted Label'); plt.tight_layout(); plt.savefig('lr_confusion_matrix.png'); type_print("Saved 'lr_confusion_matrix.png'")

type_print("\n--- Project Execution Complete ---")