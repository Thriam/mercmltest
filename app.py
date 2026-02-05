from fastapi import FastAPI
from joblib import load
import pandas as pd
import uvicorn

loaded_model = load("cust_model.pkl")

app = FastAPI(title="Thriam Shop Customer Clustering")


@app.post("/predict-cluster")
async def predict_cluster(customer_data: dict):
    new_customer = pd.DataFrame([customer_data])

    cluster = int(loaded_model.predict(new_customer)[0])

    cluster_mapping = {
        0: "High-Value Loyal",
        1: "Value-Seeking Regular",
        2: "Price-Sensitive Occasional"
    }
    suggested_offer = {
        0: "Exclusive early access to new products, Premium membership with free express delivery",
        1: "Festival discounts (10 to 15%), Loyalty reward points on every purchase",
        2: "Flash sales and coupon-based discounts, Free shipping on minimum order value"
    }

    return {
        "segment": cluster_mapping.get(cluster, "Unknown"),
        "offer": suggested_offer.get(cluster, "Unknown")
    }


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=5000,
        reload=True
    )
