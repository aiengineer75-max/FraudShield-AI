import streamlit as st


def cards(items):
    """items: list of (label, value, accent colour)."""
    html = "".join(f'<div class="card" style="--a:{c}"><small>{label}</small><div>{value}</div></div>'
                   for label, value, c in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)
