import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("Data/fraud.csv")

X = df[
    [
        "TransactionAmount",
        "TransactionTime",
        "CustomerAge"
    ]
]

y = df["Fraud"]

model = LogisticRegression()

model.fit(X, y)

st.title("💳 Fraud Detection Analytics")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Fraud Distribution")

fig, ax = plt.subplots()

df["Fraud"].value_counts().plot(
    kind="bar",
    ax=ax
)

st.pyplot(fig)

amount = st.number_input(
    "Transaction Amount",
    value=1000
)

time = st.number_input(
    "Transaction Time",
    value=12
)

age = st.number_input(
    "Customer Age",
    value=30
)

if st.button("Detect Fraud"):

    prediction = model.predict(
        [[amount, time, age]]
    )

    if prediction[0] == 1:
        st.error("⚠️ Fraudulent Transaction")
    else:
        st.success("✅ Legitimate Transaction")