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
    price = model.predict(pd.DataFrame({"size": [size]}))[0]
    return {"price": round(float(price), 2)}
