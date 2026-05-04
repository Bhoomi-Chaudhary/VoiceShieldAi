import sys
sys.path.append("src")

import streamlit as st
from realtime import record_and_analyze
from alert import send_email_alert

st.title("🚨 VoiceShield AI")

st.write("Real-time distress detection from voice")

start = st.button("Start Monitoring")

if start:
    for score, decision_result in record_and_analyze():

        if decision_result == "No Speech":
            st.info("No speech detected")
        else:
            st.metric("Distress Score", f"{score:.2f}")
            st.write(f"Decision: {decision_result}")

        # trigger alert
        if score > 0.8:
            msg = f"Emergency detected! Score: {score:.2f}"

            send_email_alert(msg)

            st.error("🚨 ALERT SENT!")