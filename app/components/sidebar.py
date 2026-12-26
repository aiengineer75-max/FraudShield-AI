from urllib.parse import quote

import streamlit as st

LOGO = ('<svg width="40" height="44" viewBox="0 0 40 44"><path d="M20 2 37 8v13c0 11-7 18-17 21C10 39 3 32 3 21V8z" '
        'fill="#111827" stroke="#F04452" stroke-width="2"/><path d="m11 23 6 6 12-14" fill="none" '
        'stroke="#10D6A0" stroke-width="3"/></svg>')


def wave(path, colour):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 400' preserveAspectRatio='none'>"
           f"<path d='{path}' fill='{colour}' fill-opacity='.07' stroke='{colour}' stroke-opacity='.25'/></svg>")
    return f'url("data:image/svg+xml,{quote(svg)}")'


RED = wave("M0 220C240 100 480 330 760 230S1200 90 1440 210V400H0Z", "#F04452")
GREEN = wave("M0 280C300 380 520 150 820 250S1220 360 1440 250V400H0Z", "#10D6A0")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');
html, body, .stApp, p, label, input, button {font-family:Inter,sans-serif;}
h1,h2,h3,.brand {font-family:'Space Grotesk',sans-serif!important; letter-spacing:-.01em;}
h1 {font-size:2.1rem!important;} h3 {font-size:1.2rem!important;}
.stApp {background-size:22px 22px,auto,auto,auto!important;}
.stApp {background:radial-gradient(#10d6a01c 1px,transparent 1.5px) 0 0/22px 22px,radial-gradient(ellipse at 90% 0%,#b91c3526,transparent 45%),
 radial-gradient(ellipse at 10% 90%,#10d6a017,transparent 45%),#080B12;}
.stApp::before,.stApp::after {content:""; position:fixed; left:-10%; bottom:0; width:120%; height:55vh;
 pointer-events:none; background:RED_WAVE center/100% 100% no-repeat; animation:drift 18s ease-in-out infinite alternate;}
.stApp::after {background-image:GREEN_WAVE; animation-duration:24s; animation-direction:alternate-reverse;}
[data-testid="stMain"] {position:relative; z-index:1;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding:2.5rem 2rem; max-width:1600px;}
section[data-testid="stSidebar"] {background:#0D1220d9; backdrop-filter:blur(18px); border-right:1px solid #ffffff14;}
[data-testid="stPageLink"] a {border-radius:10px; padding:.55rem .75rem; transition:.2s;}
[data-testid="stPageLink"] a:hover {background:#ffffff0d; transform:translateX(3px);}
.st-key-active a {background:linear-gradient(90deg,#F04452,#B91C35)!important;}
.brand {font-size:1.3rem; font-weight:700;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-bottom:14px;}
.card,[class*="st-key-panel"] {background:#111827b8; backdrop-filter:blur(14px); border:1px solid #ffffff14;
 border-radius:16px; box-shadow:0 10px 30px #0005;}
.card {padding:16px 18px; border-top:2px solid var(--a); transition:transform .2s;}
.card:hover {transform:translateY(-3px);}
.card small {color:#94A3B8; font-size:.85rem;}
.card div {color:var(--a); font:600 1.45rem 'IBM Plex Mono',monospace; overflow-wrap:anywhere;}
[class*="st-key-panel"] {padding:10px;}
[data-testid="stDataFrame"] {border:1px solid #ffffff1f; border-radius:12px; overflow:hidden;}
.alert {border-radius:14px; padding:16px 20px; margin:8px 0 14px; border:1px solid var(--a);
 border-left-width:6px; background:#111827d9;}
.alert b {color:var(--a); font-size:1.2rem;}
.st-key-panel_net path.js-line {stroke-dasharray:5 9; animation:flow 1.6s linear infinite;}
.shield {text-align:center; padding:22px 0; filter:drop-shadow(0 0 18px #10d6a080);}
.side {background:#111827c7; border:1px solid #10d6a033; border-radius:14px; padding:14px; margin-bottom:12px;}
.bar {height:7px; background:#ffffff14; border-radius:6px; margin:3px 0 10px;}
.bar i {display:block; height:100%; border-radius:6px; box-shadow:0 0 8px #10d6a066;}
.item {border-left:3px solid #F04452; padding:4px 10px; margin-top:10px;}
@keyframes drift {from {transform:translateX(-4%);} to {transform:translateX(4%) translateY(12px);}}
@keyframes flow {to {stroke-dashoffset:-28;}}
@media (prefers-reduced-motion:reduce) {*, *::before, *::after {animation:none!important; transition:none!important;}}
</style>""".replace("RED_WAVE", RED).replace("GREEN_WAVE", GREEN)


def sidebar(pages, current):
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(f'{LOGO}<div class="brand">FraudShield AI</div>'
                    '<small style="color:#94A3B8">Intelligent Transaction Security & Risk Intelligence</small>',
                    unsafe_allow_html=True)
        st.divider()
        for page in pages:
            active = page.title == current.title
            with st.container(key="active" if active else f"nav_{page.title.replace(' ', '_')}"):
                st.page_link(page)
        st.divider()
        st.caption("Predictions are risk assessments, not proof of fraud.")
