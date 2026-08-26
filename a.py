import requests
from bs4 import BeautifulSoup
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Scraping Data (using Books to Scrape - safe for scraping)
URL = "http://books.toscrape.com/"
response = requests.get(URL)
soup = BeautifulSoup(response.content, "html.parser")

books = []
for book in soup.find_all("article", class_="product_pod"):
    title = book.h3.a["title"]
    price = book.find("p", class_="price_color").text.replace("£", "")
    rating = book.p["class"][1]  # Extract rating class (e.g., 'Three')
    
    books.append({
        "Title": title,
        "Price (£)": float(price),
        "Rating": rating
    })

# 2. Data Cleaning & Structured Dataset
df = pd.DataFrame(books)

# Map string ratings to numeric values
rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
df["Rating_Numeric"] = df["Rating"].map(rating_map)

# Export to CSV (Bonus)
df.to_csv("scraped_books.csv", index=False)
print("Data saved to scraped_books.csv")

# 3. Exploratory Data Analysis
print("\nDataset Summary:")
print(df.describe())

# Visualizing Price Distribution by Rating
plt.figure(figsize=(8, 5))
sns.boxplot(x="Rating_Numeric", y="Price (£)", data=df, palette="Set2")
plt.title("Book Price Distribution across Ratings")
plt.xlabel("Rating (1 to 5 Stars)")
plt.ylabel("Price (£)")
plt.savefig("price_vs_rating.png")
plt.show()  