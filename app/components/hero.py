"""Command-centre header: shield, detection gauge and review queue (all from the test set)."""
import plotly.graph_objects as go
import streamlit as st

from components.charts import AMBER, GREEN, RED, show

SHIELD = """<div class="shield"><svg viewBox="0 0 200 230" width="100%" style="max-width:220px">
<path d="M100 6 188 36v70c0 60-38 98-88 118C50 204 12 166 12 106V36z" fill="#10D6A014" stroke="#FBBF24" stroke-width="4"/>
<path d="M100 26 170 50v56c0 47-28 79-70 98-42-19-70-51-70-98V50z" fill="none" stroke="#10D6A0" stroke-width="3"/>
<path d="M100 26v178M30 50l140 110M170 50 30 160" stroke="#10D6A055" stroke-width="1.5"/>
<circle cx="100" cy="105" r="38" fill="#0D1220" stroke="#10D6A0" stroke-width="5"/>
<circle cx="100" cy="105" r="25" fill="none" stroke="#FBBF24" stroke-width="2" stroke-dasharray="6 5"/>
<circle cx="100" cy="105" r="11" fill="#10D6A0"/></svg></div>"""


def hero(test):
    flagged = test[test["risk_level"] == "High"]
    frauds = int(test["Class"].sum())
    caught = int(flagged["Class"].sum())
    recall = caught / max(frauds, 1)
    precision = caught / max(len(flagged), 1)

    st.markdown(f"### Review queue: <span style='color:{AMBER}'>{len(flagged)} flagged transactions</span>",
                unsafe_allow_html=True)
    st.caption("Historical test data the model did not train on. This is not a live feed.")
    main, side = st.columns([3, 1])
    with main:
        left, right = st.columns([2, 3])
        left.markdown(SHIELD, unsafe_allow_html=True)
        with right:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=100 * recall,
                number={"suffix": "%", "valueformat": ".1f", "font": {"color": AMBER, "size": 52}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": GREEN, "thickness": 0.35},
                       "borderwidth": 0,
                       "steps": [{"range": [0, 50], "color": "rgba(240,68,82,0.19)"}, {"range": [50, 75], "color": "rgba(251,191,36,0.19)"},
                                 {"range": [75, 100], "color": "rgba(16,214,160,0.19)"}]}))
            show(gauge.update_layout(height=290), "Fraud detection rate (recall)", key="panel_hero")
        st.markdown(f'<div class="cards"><div class="card" style="--a:{GREEN}"><small>Frauds caught</small>'
                    f'<div>{caught} of {frauds}</div></div><div class="card" style="--a:{RED}">'
                    f'<small>Frauds missed</small><div>{frauds - caught}</div></div>'
                    f'<div class="card" style="--a:{AMBER}"><small>False alarms</small>'
                    f'<div>{len(flagged) - caught}</div></div></div>', unsafe_allow_html=True)
    with side:
        bars = "".join(f'<small>{name}: {value:.1%}</small><div class="bar"><i style="width:{value:.1%};'
                       f'background:{colour}"></i></div>'
                       for name, value, colour in [("Recall", recall, GREEN), ("Precision", precision, AMBER)])
        st.markdown(f'<div class="side"><b>Model posture</b><br>{bars}</div>', unsafe_allow_html=True)
        numbered = flagged.reset_index(drop=True)
        items = "".join(f'<div class="item"><b>Flagged #{i}</b><br><small>Amount {r.Amount:,.2f}, '
                        f'probability {r.fraud_probability:.1%}</small></div>'
                        for i, r in numbered.nlargest(5, "fraud_probability").iterrows())
        st.markdown(f'<div class="side"><b>Highest-risk transactions</b>{items}</div>', unsafe_allow_html=True)
