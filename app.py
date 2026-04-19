"""
MailSense — Soft Luxury Edition
Warm ivory · Sage green · Whisper-thin type · Silky animations
"""

import streamlit as st
import pickle
import time
import os

st.set_page_config(
    page_title="MailSense",
    page_icon="✉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

for key, val in {
    "history": [], "result": None,
    "confidence": None, "message_input": "",
    "scan_count": 0, "pending_sample": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

@st.cache_resource
def load_model():
    if not os.path.exists("spam_model.pkl"):
        st.error("spam_model.pkl not found. Run `python train.py` first.")
        st.stop()
    return pickle.load(open("spam_model.pkl", "rb"))

@st.cache_resource
def load_vectorizer():
    if not os.path.exists("vectorizer.pkl"):
        st.error("vectorizer.pkl not found. Run `python train.py` first.")
        st.stop()
    return pickle.load(open("vectorizer.pkl", "rb"))

def predict_spam(text, model, vectorizer):
    vec   = vectorizer.transform([text])
    proba = model.predict_proba(vec)[0]
    label = "SPAM" if proba[1] > 0.5 else "CLEAN"
    return label, round(float(max(proba)), 4)

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,500;0,600;1,300;1,400&family=Jost:wght@200;300;400;500;600&family=DM+Mono:wght@300;400&display=swap');

:root {
  --ivory:      #faf8f4;
  --ivory2:     #f4f1eb;
  --ivory3:     #ede8df;
  --ivory4:     #e4ddd1;
  --ivory5:     #d6cec0;
  --sage:       #5a7a5c;
  --sage2:      #4a6b4c;
  --sage3:      #3d5c3f;
  --sage-light: #e8f0e6;
  --sage-mid:   #c4d9c2;
  --rose:       #c4736a;
  --rose-light: #f5e8e6;
  --rose-mid:   #deb0aa;
  --ink:        #1e1c18;
  --ink2:       #3a3730;
  --ink3:       #6b6660;
  --ink4:       #9e9890;
  --ink5:       #c4beb5;
  --ink6:       #ddd8d0;
  --white:      #ffffff;
  --shadow-sm:  0 2px 12px rgba(94,84,70,0.06), 0 1px 3px rgba(94,84,70,0.04);
  --shadow-md:  0 8px 32px rgba(94,84,70,0.10), 0 2px 8px rgba(94,84,70,0.05);
  --shadow-lg:  0 20px 60px rgba(94,84,70,0.13), 0 4px 16px rgba(94,84,70,0.07);
  --shadow-xl:  0 32px 80px rgba(94,84,70,0.16), 0 8px 24px rgba(94,84,70,0.08);
  --serif:      'Cormorant Garamond', Georgia, serif;
  --sans:       'Jost', sans-serif;
  --mono:       'DM Mono', monospace;
  --r-sm:       12px;
  --r-md:       20px;
  --r-lg:       28px;
  --r-xl:       36px;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
  background: var(--ivory) !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stSidebar"] { display: none; }
div[data-testid="stDecoration"] { display: none; }
.stDeployButton { display: none; }

.stApp {
  background:
    radial-gradient(ellipse 100% 60% at 20% 0%,  rgba(90,122,92,0.05) 0%, transparent 55%),
    radial-gradient(ellipse 80%  50% at 85% 100%, rgba(196,115,106,0.04) 0%, transparent 50%),
    radial-gradient(ellipse 60%  40% at 50% 50%,  rgba(255,252,245,0.8) 0%, transparent 70%),
    var(--ivory) !important;
}

.shell {
  max-width: 1180px;
  margin: 0 auto;
  padding: 0 44px 100px;
}

.ms-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 36px 0 32px;
  margin-bottom: 48px;
  border-bottom: 1px solid var(--ivory4);
  animation: fadeDown 0.7s cubic-bezier(0.16,1,0.3,1) both;
}
@keyframes fadeDown {
  from { opacity:0; transform:translateY(-12px); }
  to   { opacity:1; transform:translateY(0); }
}

.ms-brand {
  display: flex;
  align-items: center;
  gap: 16px;
}
.ms-logo-wrap { position: relative; width: 52px; height: 52px; }
.ms-logo-bg {
  width: 52px; height: 52px;
  background: linear-gradient(145deg, var(--sage-light), var(--ivory3));
  border-radius: 16px;
  border: 1px solid var(--sage-mid);
  box-shadow: var(--shadow-md), inset 0 1px 0 rgba(255,255,255,0.8);
  display: flex;
  align-items: center;
  justify-content: center;
  transition: box-shadow 0.3s, transform 0.3s;
}
.ms-logo-bg:hover {
  box-shadow: var(--shadow-lg), inset 0 1px 0 rgba(255,255,255,0.9);
  transform: translateY(-1px);
}
.ms-logo-bg svg { width: 26px; height: 26px; }
.ms-name {
  font-family: var(--serif);
  font-size: 28px;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--ink);
  line-height: 1;
  margin-bottom: 3px;
}
.ms-tagline {
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 300;
  letter-spacing: 0.3em;
  text-transform: uppercase;
  color: var(--ink5);
}

.ms-nav-right { display: flex; align-items: center; gap: 10px; }
.ms-chip {
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 400;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  padding: 8px 18px;
  border-radius: 100px;
  border: 1px solid var(--ivory5);
  background: var(--white);
  color: var(--ink4);
  box-shadow: var(--shadow-sm);
  transition: all 0.2s;
}
.ms-chip:hover { border-color: var(--ivory4); box-shadow: var(--shadow-md); }
.ms-chip-live {
  background: var(--sage-light);
  border-color: var(--sage-mid);
  color: var(--sage2);
  display: flex;
  align-items: center;
  gap: 7px;
}
.live-dot {
  width: 6px; height: 6px;
  background: var(--sage);
  border-radius: 50%;
  box-shadow: 0 0 0 3px rgba(90,122,92,0.2);
  animation: livePulse 2.5s ease-in-out infinite;
}
@keyframes livePulse {
  0%,100% { box-shadow: 0 0 0 3px rgba(90,122,92,0.2); }
  50%      { box-shadow: 0 0 0 6px rgba(90,122,92,0.08); }
}

.ms-hero {
  text-align: center;
  margin-bottom: 64px;
  animation: fadeUp 0.8s cubic-bezier(0.16,1,0.3,1) 0.1s both;
}
@keyframes fadeUp {
  from { opacity:0; transform:translateY(20px); }
  to   { opacity:1; transform:translateY(0); }
}
.ms-hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 400;
  letter-spacing: 0.35em;
  text-transform: uppercase;
  color: var(--sage2);
  margin-bottom: 22px;
}
.ms-hero-eyebrow::before,
.ms-hero-eyebrow::after {
  content: "";
  width: 28px; height: 1px;
  background: var(--sage-mid);
}
.ms-hero-title {
  font-family: var(--serif);
  font-size: clamp(48px, 6vw, 80px);
  font-weight: 300;
  letter-spacing: 0.01em;
  line-height: 1.05;
  color: var(--ink);
  margin-bottom: 18px;
}
.ms-hero-title em {
  font-style: italic;
  font-weight: 400;
  color: var(--sage2);
}
.ms-hero-sub {
  font-family: var(--sans);
  font-size: 15px;
  font-weight: 300;
  color: var(--ink4);
  letter-spacing: 0.02em;
  line-height: 1.8;
  max-width: 460px;
  margin: 0 auto;
}

.fcard {
  background: var(--white);
  border: 1px solid var(--ivory4);
  border-radius: var(--r-xl);
  padding: 36px 40px;
  margin-bottom: 20px;
  box-shadow: var(--shadow-md);
  position: relative;
  overflow: hidden;
  transition: box-shadow 0.35s, transform 0.35s, border-color 0.35s;
  animation: cardRise 0.7s cubic-bezier(0.16,1,0.3,1) 0.15s both;
}
@keyframes cardRise {
  from { opacity:0; transform:translateY(24px); }
  to   { opacity:1; transform:translateY(0); }
}
.fcard:hover {
  box-shadow: var(--shadow-xl);
  border-color: var(--ivory3);
  transform: translateY(-2px);
}
.fcard::before {
  content: "";
  position: absolute;
  top: 0; left: 15%; right: 15%;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.9), transparent);
}

.fcard-hd {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 24px;
  padding-bottom: 20px;
  border-bottom: 1px solid var(--ivory3);
}
.fcard-icon {
  width: 38px; height: 38px;
  border-radius: var(--r-sm);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 16px;
  flex-shrink: 0;
  box-shadow: var(--shadow-sm);
}
.icon-sage { background: var(--sage-light); border: 1px solid var(--sage-mid); }
.icon-rose { background: var(--rose-light); border: 1px solid var(--rose-mid); }
.icon-warm { background: var(--ivory2);     border: 1px solid var(--ivory4); }
.fcard-title {
  font-family: var(--sans);
  font-size: 13px;
  font-weight: 500;
  letter-spacing: 0.06em;
  color: var(--ink2);
  flex: 1;
}
.fcard-count {
  font-family: var(--mono);
  font-size: 10px;
  color: var(--ink5);
  background: var(--ivory2);
  border: 1px solid var(--ivory4);
  padding: 3px 10px;
  border-radius: 100px;
}

.stTextArea > label { display: none !important; }
.stTextArea textarea {
  background: var(--ivory2) !important;
  color: var(--ink) !important;
  border: 1px solid var(--ivory4) !important;
  border-radius: 20px !important;
  padding: 20px 24px !important;
  font-family: var(--sans) !important;
  font-size: 14px !important;
  font-weight: 300 !important;
  line-height: 1.9 !important;
  resize: none !important;
  caret-color: var(--sage) !important;
  transition: all 0.3s !important;
  box-shadow: inset 0 2px 8px rgba(94,84,70,0.04) !important;
}
.stTextArea textarea:focus {
  border-color: var(--sage-mid) !important;
  background: var(--ivory) !important;
  box-shadow: inset 0 2px 8px rgba(94,84,70,0.03), 0 0 0 4px rgba(90,122,92,0.08) !important;
  outline: none !important;
}
.stTextArea textarea::placeholder {
  color: var(--ink5) !important;
  font-weight: 300 !important;
  font-style: italic !important;
}

.meta-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 12px;
  font-family: var(--mono);
  font-size: 10px;
  color: var(--ink5);
  letter-spacing: 0.08em;
}
.meta-pill {
  background: var(--ivory2);
  border: 1px solid var(--ivory4);
  padding: 3px 12px;
  border-radius: 100px;
  color: var(--ink4);
}

div[data-testid="stButton"] > button {
  width: 100% !important;
  padding: 17px 32px !important;
  border-radius: 100px !important;
  font-family: var(--sans) !important;
  font-weight: 500 !important;
  font-size: 12px !important;
  letter-spacing: 0.3em !important;
  text-transform: uppercase !important;
  background: var(--sage) !important;
  border: none !important;
  color: var(--white) !important;
  cursor: pointer !important;
  transition: all 0.3s !important;
  box-shadow: 0 4px 20px rgba(90,122,92,0.35), 0 1px 0 rgba(255,255,255,0.15) inset !important;
}
div[data-testid="stButton"] > button:hover {
  background: var(--sage2) !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 32px rgba(90,122,92,0.45), 0 1px 0 rgba(255,255,255,0.2) inset !important;
  letter-spacing: 0.36em !important;
}
div[data-testid="stButton"] > button:active {
  transform: translateY(0) !important;
  box-shadow: 0 2px 10px rgba(90,122,92,0.3) !important;
}

.result-card {
  border-radius: var(--r-xl);
  padding: 36px;
  position: relative;
  overflow: hidden;
  animation: resultBloom 0.6s cubic-bezier(0.16,1,0.3,1) both;
}
@keyframes resultBloom {
  from { opacity:0; transform: scale(0.95) translateY(16px); }
  to   { opacity:1; transform: scale(1)    translateY(0); }
}
.rc-spam {
  background: linear-gradient(145deg, #fff5f4, #fef0ee);
  border: 1px solid var(--rose-mid);
  box-shadow: 0 12px 48px rgba(196,115,106,0.12), 0 2px 8px rgba(196,115,106,0.08);
}
.rc-clean {
  background: linear-gradient(145deg, #f4f8f4, #eef5ee);
  border: 1px solid var(--sage-mid);
  box-shadow: 0 12px 48px rgba(90,122,92,0.1), 0 2px 8px rgba(90,122,92,0.06);
}
.rc-spam::before {
  content: "";
  position: absolute;
  top: -80px; right: -80px;
  width: 220px; height: 220px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(196,115,106,0.1), transparent 65%);
  pointer-events: none;
}
.rc-clean::before {
  content: "";
  position: absolute;
  top: -80px; right: -80px;
  width: 220px; height: 220px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(90,122,92,0.08), transparent 65%);
  pointer-events: none;
}

.rc-top { display: flex; align-items: center; gap: 18px; margin-bottom: 28px; }
.rc-emblem {
  width: 64px; height: 64px;
  border-radius: 20px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 26px;
  flex-shrink: 0;
  box-shadow: var(--shadow-md);
}
.emblem-spam  { background: linear-gradient(145deg, #fce8e6, #f8d8d5); border: 1px solid var(--rose-mid); }
.emblem-clean { background: linear-gradient(145deg, #e6f0e6, #d8e8d8); border: 1px solid var(--sage-mid); }
.rc-label {
  font-family: var(--sans);
  font-size: 10px;
  font-weight: 400;
  letter-spacing: 0.3em;
  text-transform: uppercase;
  margin-bottom: 6px;
}
.rl-spam  { color: var(--rose); }
.rl-clean { color: var(--sage); }
.rc-verdict {
  font-family: var(--serif);
  font-size: clamp(36px, 4.5vw, 54px);
  font-weight: 500;
  letter-spacing: 0.03em;
  line-height: 1;
}
.rv-spam  { color: var(--rose); }
.rv-clean { color: var(--sage3); }
.rc-desc {
  font-family: var(--sans);
  font-size: 13px;
  font-weight: 300;
  color: var(--ink3);
  line-height: 1.7;
  margin-top: 6px;
}

.rc-conf-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 400;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--ink5);
  margin-bottom: 10px;
}
.rc-pct { font-family: var(--serif); font-size: 22px; font-weight: 500; }
.pct-spam  { color: var(--rose); }
.pct-clean { color: var(--sage2); }
.rc-track {
  height: 4px;
  background: rgba(94,84,70,0.08);
  border-radius: 100px;
  overflow: hidden;
  margin-bottom: 28px;
}
.rc-fill { height: 100%; border-radius: 100px; transition: width 1.4s cubic-bezier(0.4,0,0.2,1); }
.fill-spam  { background: linear-gradient(90deg, var(--rose-mid), var(--rose)); }
.fill-clean { background: linear-gradient(90deg, var(--sage-mid), var(--sage2)); }

.rc-stats { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; }
.rc-stat {
  background: rgba(255,255,255,0.7);
  border: 1px solid rgba(94,84,70,0.08);
  border-radius: 16px;
  padding: 14px;
  text-align: center;
  backdrop-filter: blur(8px);
  box-shadow: var(--shadow-sm);
  transition: all 0.2s;
}
.rc-stat:hover {
  background: rgba(255,255,255,0.95);
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
.rc-stat-val {
  font-family: var(--serif);
  font-size: 26px;
  font-weight: 500;
  color: var(--ink2);
  line-height: 1;
}
.rc-stat-lbl {
  font-family: var(--sans);
  font-size: 9px;
  font-weight: 400;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--ink5);
  margin-top: 5px;
}

.ms-idle {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 56px 20px;
  text-align: center;
}
.ms-idle-orb {
  width: 80px; height: 80px;
  background: linear-gradient(145deg, var(--sage-light), var(--ivory3));
  border-radius: 50%;
  border: 1px solid var(--sage-mid);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 28px;
  margin-bottom: 22px;
  box-shadow: var(--shadow-md);
  animation: orbBreathe 4s ease-in-out infinite;
}
@keyframes orbBreathe {
  0%,100% { transform:scale(1);    box-shadow: var(--shadow-md); }
  50%      { transform:scale(1.06); box-shadow: var(--shadow-lg); }
}
.ms-idle-title {
  font-family: var(--serif);
  font-size: 22px;
  font-weight: 400;
  font-style: italic;
  color: var(--ink3);
  margin-bottom: 8px;
}
.ms-idle-sub {
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 300;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--ink5);
}

.samples-hint {
  font-family: var(--sans);
  font-size: 11px;
  font-weight: 300;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--ink5);
  margin-bottom: 14px;
}

.hist-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 16px;
  background: var(--ivory2);
  border: 1px solid var(--ivory4);
  border-radius: 14px;
  margin-bottom: 8px;
  transition: all 0.2s;
  animation: histFade 0.35s ease both;
}
@keyframes histFade { from{opacity:0;transform:translateX(-6px)} to{opacity:1;transform:none} }
.hist-row:hover {
  background: var(--white);
  border-color: var(--ivory3);
  box-shadow: var(--shadow-sm);
  transform: translateX(2px);
}
.hbadge {
  font-family: var(--sans);
  font-size: 9px;
  font-weight: 500;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  padding: 4px 10px;
  border-radius: 8px;
  flex-shrink: 0;
}
.hb-spam  { background: var(--rose-light); border: 1px solid var(--rose-mid); color: var(--rose); }
.hb-clean { background: var(--sage-light); border: 1px solid var(--sage-mid); color: var(--sage2); }
.hmsg {
  font-family: var(--sans);
  font-size: 12px;
  font-weight: 300;
  color: var(--ink3);
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.hpct { font-family: var(--mono); font-size: 11px; color: var(--ink5); flex-shrink: 0; }

.ms-footer {
  margin-top: 72px;
  padding: 28px 0 0;
  border-top: 1px solid var(--ivory3);
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.ms-footer-brand {
  font-family: var(--serif);
  font-size: 20px;
  font-weight: 400;
  font-style: italic;
  color: var(--ink3);
}
.ms-footer-info {
  font-family: var(--sans);
  font-size: 10px;
  font-weight: 300;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--ink5);
  text-align: right;
  line-height: 2;
}
.ms-footer-dots {
  display: flex;
  gap: 8px;
  align-items: center;
  margin-top: 12px;
  justify-content: flex-end;
}
.fdot { width: 6px; height: 6px; border-radius: 50%; }

[data-testid="stHorizontalBlock"] { gap: 28px !important; }
.stAlert {
  border-radius: 16px !important;
  font-family: var(--sans) !important;
  font-size: 12px !important;
  font-weight: 300 !important;
  background: var(--ivory2) !important;
  border: 1px solid var(--ivory4) !important;
  color: var(--ink3) !important;
}
.stSpinner > div { color: var(--sage) !important; }
</style>
""", unsafe_allow_html=True)

LOGO_SVG = """<svg viewBox="0 0 26 26" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="sg" x1="0" y1="0" x2="26" y2="26" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#5a7a5c"/>
      <stop offset="100%" stop-color="#3d5c3f"/>
    </linearGradient>
  </defs>
  <rect x="2" y="7" width="22" height="15" rx="3.5" stroke="url(#sg)" stroke-width="1.6" fill="none"/>
  <path d="M2 10.5L13 17.5L24 10.5" stroke="url(#sg)" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
  <circle cx="20" cy="7" r="5" fill="#e8f0e6" stroke="url(#sg)" stroke-width="1.4"/>
  <path d="M17.8 7l1.6 1.8L22.4 5" stroke="url(#sg)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

SAMPLES = {
    "🎁 Prize Scam":  "Congratulations! You've won a FREE iPhone 15! Click here NOW to claim your prize before it expires!",
    "💸 Money":       "EARN $5000/WEEK from home! 100% guaranteed! No experience needed. Act now! Limited offer!!!",
    "🔐 Phishing":    "Dear Customer, your account has been suspended. Verify your password at http://secure-bank-login.xyz",
    "📧 Normal":      "Hey, are we still on for lunch tomorrow at 1pm? Let me know if you need to reschedule.",
    "📅 Meeting":     "Hi team, project review is scheduled for Monday at 3 PM. Please come prepared with updates.",
    "😊 Friendly":    "Thanks for your help with the report last night! Really appreciate it, you saved the day!",
}

def main():
    inject_css()
    model      = load_model()
    vectorizer = load_vectorizer()

    st.markdown('<div class="shell">', unsafe_allow_html=True)

    sc = st.session_state.scan_count

    # ── HEADER ──
    st.markdown(f"""
<div class="ms-header">
  <div class="ms-brand">
    <div class="ms-logo-wrap">
      <div class="ms-logo-bg">{LOGO_SVG}</div>
    </div>
    <div class="ms-name-group">
      <div class="ms-name">MailSense</div>
      <div class="ms-tagline">Intelligent Mail Analysis</div>
    </div>
  </div>
  <div class="ms-nav-right">
    <span class="ms-chip ms-chip-live"><span class="live-dot"></span>Model Active</span>
    <span class="ms-chip">{sc:,} scans</span>
  </div>
</div>
""", unsafe_allow_html=True)

    # ── HERO ──
    st.markdown("""
<div class="ms-hero">
  <div class="ms-hero-eyebrow">AI-Powered Classification</div>
  <div class="ms-hero-title">Know if your email is<br><em>safe or suspicious</em></div>
  <div class="ms-hero-sub">Paste any message and MailSense will instantly tell you if it's spam — powered by machine learning.</div>
</div>
""", unsafe_allow_html=True)

    left, right = st.columns([11, 9], gap="large")

    with left:
        # ── Input card ──
        cc = len(st.session_state.get("message_input", ""))
        wc = len(st.session_state.get("message_input", "").split()) if st.session_state.get("message_input", "").strip() else 0

        st.markdown(f"""
<div class="fcard">
  <div class="fcard-hd">
    <div class="fcard-icon icon-sage">✉️</div>
    <div class="fcard-title">Your Message</div>
    <div class="fcard-count">{cc} chars</div>
  </div>
""", unsafe_allow_html=True)

        # Apply pending sample BEFORE widget renders, then clear staging var
        if st.session_state.pending_sample is not None:
            st.session_state.message_input = st.session_state.pending_sample
            st.session_state.pending_sample = None

        user_input = st.text_area(
            label="msg",
            placeholder="Paste your email or SMS message here…",
            height=196,
            key="message_input",
            label_visibility="collapsed",
        )

        cc2 = len(user_input)
        wc2 = len(user_input.split()) if user_input.strip() else 0
        st.markdown(f"""
<div class="meta-row">
  <span style="font-style:italic">ready for analysis</span>
  <span class="meta-pill">{cc2} chars · {wc2} words</span>
</div>
""", unsafe_allow_html=True)
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        predict_btn = st.button("Analyse Message", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Samples card ──
        st.markdown("""
<div class="fcard" style="animation-delay:0.05s;">
  <div class="fcard-hd">
    <div class="fcard-icon icon-warm">⚡</div>
    <div class="fcard-title">Try a Sample</div>
  </div>
  <div class="samples-hint">Click any sample to auto-fill above</div>
""", unsafe_allow_html=True)

        cols = st.columns(3)
        for i, (label, msg) in enumerate(SAMPLES.items()):
            with cols[i % 3]:
                if st.button(label, key=f"s_{i}", use_container_width=True):
                    st.session_state.pending_sample = msg
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        # ── Result card ──
        st.markdown("""
<div class="fcard" style="animation-delay:0.1s;">
  <div class="fcard-hd">
    <div class="fcard-icon icon-sage">🔍</div>
    <div class="fcard-title">Classification Result</div>
  </div>
""", unsafe_allow_html=True)

        if predict_btn:
            if not user_input.strip():
                st.warning("Please enter a message before analysing.")
            else:
                with st.spinner("Analysing…"):
                    time.sleep(0.6)
                    label, confidence = predict_spam(user_input, model, vectorizer)
                st.session_state.result     = label
                st.session_state.confidence = confidence
                st.session_state.scan_count += 1
                st.session_state.history.append(
                    {"text": user_input, "label": label, "confidence": confidence}
                )
                st.rerun()

        if st.session_state.result:
            label      = st.session_state.result
            confidence = st.session_state.confidence
            is_spam    = label == "SPAM"
            pct        = int(confidence * 100)
            last       = st.session_state.history[-1]["text"]
            wc3, cc3   = len(last.split()), len(last)

            rc   = "rc-spam"     if is_spam else "rc-clean"
            emb  = "emblem-spam" if is_spam else "emblem-clean"
            rl   = "rl-spam"     if is_spam else "rl-clean"
            rv   = "rv-spam"     if is_spam else "rv-clean"
            pct_c= "pct-spam"    if is_spam else "pct-clean"
            fc   = "fill-spam"   if is_spam else "fill-clean"
            icon = "🚨"           if is_spam else "✅"
            tag  = "Threat Detected"  if is_spam else "Message Cleared"
            word = "Spam"             if is_spam else "Safe"
            desc = ("This message shows patterns associated with spam or phishing. "
                    "Avoid clicking any links."
                    if is_spam else
                    "No threats detected. This message appears genuine and safe to read.")

            st.markdown(f"""
<div class="result-card {rc}">
  <div class="rc-top">
    <div class="rc-emblem {emb}">{icon}</div>
    <div>
      <div class="rc-label {rl}">{tag}</div>
      <div class="rc-verdict {rv}">{word}</div>
      <div class="rc-desc">{desc}</div>
    </div>
  </div>
  <div class="rc-conf-row">
    <span>Confidence</span>
    <span class="rc-pct {pct_c}">{pct}%</span>
  </div>
  <div class="rc-track">
    <div class="rc-fill {fc}" style="width:{pct}%"></div>
  </div>
  <div class="rc-stats">
    <div class="rc-stat">
      <div class="rc-stat-val">{pct}%</div>
      <div class="rc-stat-lbl">Certainty</div>
    </div>
    <div class="rc-stat">
      <div class="rc-stat-val">{wc3}</div>
      <div class="rc-stat-lbl">Words</div>
    </div>
    <div class="rc-stat">
      <div class="rc-stat-val">{cc3}</div>
      <div class="rc-stat-lbl">Characters</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="ms-idle">
  <div class="ms-idle-orb">✉️</div>
  <div class="ms-idle-title">Awaiting your message</div>
  <div class="ms-idle-sub">Paste text · Click analyse</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ── History ──
        if st.session_state.history:
            st.markdown("""
<div class="fcard" style="animation-delay:0.15s;">
  <div class="fcard-hd">
    <div class="fcard-icon icon-warm">🕓</div>
    <div class="fcard-title">Recent Scans</div>
  </div>
""", unsafe_allow_html=True)
            for entry in reversed(st.session_state.history[-5:]):
                is_s  = entry["label"] == "SPAM"
                bc    = "hb-spam" if is_s else "hb-clean"
                snip  = entry["text"][:46] + ("…" if len(entry["text"]) > 46 else "")
                pstr  = f"{int(entry['confidence']*100)}%"
                st.markdown(f"""
<div class="hist-row">
  <span class="hbadge {bc}">{entry['label']}</span>
  <span class="hmsg">{snip}</span>
  <span class="hpct">{pstr}</span>
</div>
""", unsafe_allow_html=True)
            if st.button("Clear History", key="clear", use_container_width=True):
                st.session_state.history    = []
                st.session_state.result     = None
                st.session_state.confidence = None
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    # ── FOOTER ──
    st.markdown("""
<div class="ms-footer">
  <div class="ms-footer-brand">MailSense</div>
  <div class="ms-footer-info">
    Logistic Regression · TF-IDF · scikit-learn · Streamlit
    <div class="ms-footer-dots">
      <div class="fdot" style="background:#5a7a5c;"></div>
      <div class="fdot" style="background:#c4736a;"></div>
      <div class="fdot" style="background:#c4beb5;"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()