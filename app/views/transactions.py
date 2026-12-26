import pandas as pd
import streamlit as st

from components.charts import badges
from components.data import dataset
from src.data_loader import validate


def render():
    st.title("Transaction Explorer")
    upload = st.file_uploader("Explore your own CSV (optional)", type="csv")
    try:
        df = validate(pd.read_csv(upload), require_target=False) if upload else dataset()
    except ValueError as error:
        st.error(f"Invalid file: {error}")
        return
    df = df.rename_axis("ID").reset_index()

    a, b, c = st.columns(3)
    kind = a.selectbox("Type", ["All", "Normal", "Fraud"], disabled="Class" not in df)
    low = b.number_input("Minimum amount", 0.0, value=0.0)
    high = c.number_input("Maximum amount", 0.0, value=float(df["Amount"].max()))
    search = a.text_input("Search by ID (row number)").strip()
    order = b.selectbox("Sort by amount", ["Original order", "Highest first", "Lowest first"])

    view = df[df["Amount"].between(low, high)]
    if kind != "All" and "Class" in view:
        view = view[view["Class"] == int(kind == "Fraud")]
    if search:
        view = view[view["ID"].astype(str) == search]
    if order != "Original order":
        view = view.sort_values("Amount", ascending=order == "Lowest first")

    st.write(f"{len(view):,} matching transactions (table shows up to 1,000)")
    table = view.head(1000)
    if "Class" in table:
        table = table.assign(Status=table["Class"].map({0: "Legitimate", 1: "Fraud"}))
        table = table[["ID", "Status", "Amount", "Time"] + [f"V{i}" for i in range(1, 29)]]
    st.dataframe(badges(table), hide_index=True, height=460)
    st.download_button("Download filtered data (up to 50,000 rows)",
                       view.head(50000).to_csv(index=False), "filtered.csv", "text/csv")
    if len(view):
        chosen = st.selectbox("Transaction details", view["ID"].head(1000))
        st.dataframe(view[view["ID"] == chosen].T.astype(str))
