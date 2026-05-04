import smtplib
from email.mime.text import MIMEText

EMAIL = "bhoomic773@gmail.com"
PASSWORD = "xrxorcakluipftvq"
TO_EMAIL = "bpschaudhary28@gmail.com"

def send_email_alert(message):
    msg = MIMEText(message)
    msg["Subject"] = "🚨 VoiceShield Alert"
    msg["From"] = EMAIL
    msg["To"] = TO_EMAIL

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(EMAIL, PASSWORD)
        server.send_message(msg)

