import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style theme
sns.set_theme(style="whitegrid")

# 1. Generate Sample Dataset
np.random.seed(42)
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Books']

data = {
    'Month': np.repeat(months, 4),
    'Category': categories * 12,
    'Sales': np.random.randint(2000, 10000, size=48),
    'Profit': np.random.randint(300, 2500, size=48),
    'Discount_Percent': np.random.uniform(5, 30, size=48),
    'Customer_Age': np.random.randint(18, 65, size=48)
}

df = pd.DataFrame(data)

# 2. Setup 2x2 Visualization Grid Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Data Visualization Dashboard: Sales Performance & Insights', fontsize=16, fontweight='bold')

# Plot 1: Line Chart - Monthly Sales Trend by Category
sns.lineplot(ax=axes[0, 0], data=df, x='Month', y='Sales', hue='Category', marker='o', linewidth=2)
axes[0, 0].set_title('1. Monthly Sales Trend by Category', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Month')
axes[0, 0].set_ylabel('Sales ($)')
axes[0, 0].tick_params(axis='x', rotation=45)

# Plot 2: Bar Chart - Total Sales per Category
category_sales = df.groupby('Category')['Sales'].sum().reset_index()
sns.barplot(ax=axes[0, 1], data=category_sales, x='Category', y='Sales', palette='Blues_d')
axes[0, 1].set_title('2. Total Sales per Category', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Category')
axes[0, 1].set_ylabel('Total Revenue ($)')

# Plot 3: Scatter Plot - Sales vs Profit (Colored by Category)
sns.scatterplot(
    ax=axes[1, 0], 
    data=df, 
    x='Sales', 
    y='Profit', 
    hue='Category', 
    size='Discount_Percent', 
    sizes=(30, 200), 
    palette='viridis'
)
axes[1, 0].set_title('3. Profit vs Sales (Size = Discount %)', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Sales ($)')
axes[1, 0].set_ylabel('Profit ($)')

# Plot 4: Pie Chart - Market Share by Category
axes[1, 1].pie(
    category_sales['Sales'], 
    labels=category_sales['Category'], 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=sns.color_palette('pastel')
)
axes[1, 1].set_title('4. Category Revenue Market Share', fontsize=12, fontweight='bold')

# Adjust layout and save dashboard image
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('data_visualization_dashboard.png', dpi=300)
plt.show()