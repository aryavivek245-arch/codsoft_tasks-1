import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Generate Synthetic Customer Dataset
np.random.seed(42)
n_customers = 300

data = {
    'CustomerID': range(1001, 1001 + n_customers),
    'Age': np.random.randint(18, 65, size=n_customers),
    'Location': np.random.choice(['Urban', 'Suburban', 'Rural'], size=n_customers, p=[0.5, 0.3, 0.2]),
    'Annual_Income_k': np.random.randint(15, 120, size=n_customers),
    'Spending_Score': np.random.randint(1, 100, size=n_customers),
    'Total_Purchases': np.random.randint(1, 50, size=n_customers)
}

df = pd.DataFrame(data)

# 2. Customer Segmentation using K-Means Clustering
X = df[['Annual_Income_k', 'Spending_Score']]

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# Map clusters to descriptive customer segments
cluster_labels = {
    0: 'Low Income, Low Spending',
    1: 'High Income, High Spending (VIP)',
    2: 'Low Income, High Spending',
    3: 'High Income, Low Spending'
}
df['Customer_Segment'] = df['Cluster'].map(cluster_labels)

# 3. Identify Most Valuable Customer Groups
segment_summary = df.groupby('Customer_Segment').agg({
    'CustomerID': 'count',
    'Annual_Income_k': 'mean',
    'Spending_Score': 'mean',
    'Total_Purchases': 'mean'
}).rename(columns={'CustomerID': 'Customer_Count'}).reset_index()

print("Customer Segmentation Summary:")
print(segment_summary)

# 4. Visual Reports
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual_Income_k', 
    y='Spending_Score', 
    hue='Customer_Segment', 
    style='Location',
    data=df, 
    palette='Set1', 
    s=80
)
plt.title('Customer Segmentation: Income vs Spending Score')
plt.xlabel('Annual Income ($k)')
plt.ylabel('Spending Score (1-100)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('customer_clusters.png')
plt.show()