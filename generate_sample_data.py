"""
generate_sample_data.py
------------------------
Creates a SMALL, SYNTHETIC sample dataset so the project structure can be
demonstrated end-to-end. This is NOT real housing data and predictions
made from a model trained on it are NOT meaningful for real-world use.
See README.md for links to real public house-price datasets.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 600  # number of synthetic rows

locations = [
    "Coimbatore", "Chennai", "Bengaluru", "Mumbai",
    "Pune", "Hyderabad", "Delhi", "Kochi"
]
# Rough relative price multiplier per city (synthetic, not real market data)
location_price_factor = {
    "Coimbatore": 1.0, "Chennai": 1.3, "Bengaluru": 1.6, "Mumbai": 2.4,
    "Pune": 1.5, "Hyderabad": 1.4, "Delhi": 1.9, "Kochi": 1.1
}

area = np.random.randint(500, 4500, N)
bedrooms = np.random.randint(1, 6, N)
bathrooms = np.clip(bedrooms - np.random.randint(0, 2, N), 1, None)
floors = np.random.randint(1, 4, N)
parking = np.random.randint(0, 4, N)
house_age = np.random.randint(0, 40, N)
location = np.random.choice(locations, N)

base_price_per_sqft = 3500  # INR, purely synthetic baseline

price = []
for i in range(N):
    factor = location_price_factor[location[i]]
    p = area[i] * base_price_per_sqft * factor
    p += bedrooms[i] * 150000
    p += bathrooms[i] * 80000
    p += floors[i] * 50000
    p += parking[i] * 40000
    p -= house_age[i] * 10000
    p += np.random.normal(0, 150000)  # noise
    price.append(max(p, 300000))  # floor price so it never goes negative

df = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "floors": floors,
    "parking": parking,
    "house_age": house_age,
    "location": location,
    "price": np.round(price, -3).astype(int)
})

# Inject a few missing values and a duplicate row ON PURPOSE so that the
# preprocessing code in train_model.py has something real to clean.
df.loc[df.sample(10, random_state=1).index, "bathrooms"] = np.nan
df.loc[df.sample(5, random_state=2).index, "location"] = np.nan
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # duplicate row

df.to_csv("dataset/house_data.csv", index=False)
print(f"Sample dataset created: dataset/house_data.csv ({len(df)} rows)")
