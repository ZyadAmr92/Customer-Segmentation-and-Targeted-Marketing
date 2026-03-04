import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def generate_customer_data(n_samples=5000, random_state=42):
    """Generates synthetic customer data for segmentation."""
    np.random.seed(random_state)
    
    # Base features
    age = np.random.randint(18, 70, n_samples)
    income = np.random.normal(loc=30000, scale=10000, size=n_samples)
    spending = np.random.normal(loc=2500, scale=1500, size=n_samples)
    transactions = np.random.randint(5, 30, n_samples)
    loyalty = np.random.rand(n_samples) * 5
    satisfaction = np.random.rand(n_samples) * 5

    # RFM Features (for Mod 7)
    recency = np.random.randint(1, 365, n_samples)
    frequency = np.random.randint(1, 50, n_samples)
    monetary = np.random.normal(loc=500, scale=300, size=n_samples)
    
    # Introduce clusters/segments for better segmentation results
    # Segment 1: High Income, High Spending
    income[0:1000] = np.random.normal(loc=60000, scale=5000, size=1000)
    spending[0:1000] = np.random.normal(loc=5000, scale=1000, size=1000)
    
    # Segment 2: Low Income, Low Spending, High Loyalty
    income[1000:2000] = np.random.normal(loc=15000, scale=3000, size=1000)
    spending[1000:2000] = np.random.normal(loc=1000, scale=300, size=1000)
    loyalty[1000:2000] = np.random.rand(1000) * 2 + 3
    
    # Segment 3: Average, Older
    age[2000:3000] = np.random.randint(45, 75, 1000)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Income': income,
        'Spending': spending,
        'Transactions': transactions,
        'Loyalty_Score': loyalty,
        'Satisfaction_Score': satisfaction,
        'Recency': recency,
        'Frequency': frequency,
        'Monetary': monetary
    })
    
    # Feature Engineering (as implied by the notebook output)
    df['Spending_Per_Transaction'] = df['Spending'] / df['Transactions']
    df['Income_Spending_Ratio'] = df['Spending'] / df['Income']
    
    # Ensure no negative values
    df = df.clip(lower=0)

    # Log transform highly skewed features for better scaling performance
    for col in ['Income', 'Spending', 'Monetary']:
        df[col] = np.log1p(df[col])
    
    return df

def preprocess_data(df):
    """Scales the numerical features."""
    # Select features for clustering
    features = df.columns.tolist()
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Scale the data
    scaled_data = scaler.fit_transform(df[features])
    scaled_df = pd.DataFrame(scaled_data, columns=features)
    
    return scaled_df, scaler

if __name__ == '__main__':
    # Example usage and saving the scaler for later use (Mod 4)
    from joblib import dump
    
    print("Generating and preprocessing data...")
    data = generate_customer_data()
    scaled_data, scaler = preprocess_data(data)
    
    # Save the scaler for the API (Mod 4)
    dump(scaler, 'scaler.joblib')
    
    print(f"Data shape: {scaled_data.shape}")
    print(scaled_data.head())
