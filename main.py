from fastapi import FastAPI, Query
import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.DataFrame(
    {
        "size": [50, 80, 120],
        "price": [100, 160, 240],
    }
)

model = LinearRegression()
model.fit(data[["size"]], data["price"])

app = FastAPI()


@app.get("/predict")
def predict(size: float = Query(gt=0)):
    new = pd.DataFrame({"size": [size]})
    price = model.predict(new)[0]
    print(f"size={size} price={price:.2f}", flush=True)
    return {"price": round(float(price), 2)}
