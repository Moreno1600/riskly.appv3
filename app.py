import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import google.generativeai as genai

# 1
st.set_page_config(
    page_title="RISKLY | Control & Risk Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0B1020;
    color: #F8FAFC;
}

h1 { font-size: 56px; font-weight: 800; letter-spacing: -1px; margin-bottom: 10px; }
h2 { font-size: 32px; font-weight: 700; margin-top: 60px; }
h3 { font-size: 22px; font-weight: 600; }
p { color: #CBD5E1; font-size: 16px; line-height: 1.6; }

.accent {
    background: linear-gradient(90deg, #22D3EE, #A855F7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

section[data-testid="stSidebar"] {
    background-color: #0B1020;
    border-right: 1px solid #1E293B;
}

.card, [data-testid="stMetric"] {
    background: linear-gradient(145deg, #0F172A, #020617);
    border: 1px solid #1E293B;
    border-radius: 18px;
    padding: 26px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
}

[data-testid="stFileUploader"] {
    background: #0F172A;
    border: 1px dashed #334155;
    border-radius: 18px;
    padding: 30px;
}

[data-testid="stDataFrame"] {
    border-radius: 18px;
    border: 1px solid #1E293B;
}

div.stButton > button {
    background: linear-gradient(135deg, #22D3EE 0%, #0ea5e9 100%);
    color: #020617 !important;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1rem !important;
    width: 100%;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    transition: all 0.2s;
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(34, 211, 238, 0.3);
}

div.stButton { margin-bottom: 8px; }

div[data-testid="stChatInput"] {
    margin-top: 10px !important;
    padding-top: 0px !important;
}

.section-label {
    font-size: 0.85rem;
    color: #94a3b8;
    margin-bottom: 8px;
    margin-top: 5px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.stChatMessage {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 10px;
}

hr { border-color: #1E293B; margin: 60px 0; }
</style>
""", unsafe_allow_html=True)

# 3
if "messages" not in st.session_state:
    st.session_state.messages = []

def handle_ai_query(user_query, risk_context):
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    if "GEMINI_API_KEY" not in st.secrets:
        st.session_state.messages.append({
            "role": "assistant", 
            "content": "**System Error:** I cannot find your GEMINI_API_KEY. Please make sure you created the .streamlit/secrets.toml file."
        })
        return

    try:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        system_prompt = f"""
        You are a Forensic Audit Partner using the RISKLY platform.
        
        CURRENT RISK CONTEXT:
        - Total Transactions: {risk_context['total_txns']}
        - High Risk Flags: {risk_context['total_anomalies']}
        - Weekend Entries: {risk_context['weekend_cnt']}
        - Round Dollar Entries: {risk_context['round_cnt']} 
        - Professional Skepticism Level: {risk_context['skepticism']}
        
        User Question: {user_query}
        
        Task:
        Provide a concise, risk-focused answer (under 3 sentences). 
        Focus on internal controls, fraud risk factors (SAS 99), and audit assertions.
        Do NOT use LaTeX formatting.
        """
        
        with st.spinner("Analyzing risk patterns..."):
            response = model.generate_content(system_prompt)
            bot_reply = response.text.replace("$", "\\$")
            
        st.session_state.messages.append({"role": "assistant", "content": bot_reply})
        
    except Exception as e:
        st.session_state.messages.append({
            "role": "assistant", 
            "content": f"**AI Error:** {str(e)}"
        })

# 4
st.markdown("""
<div style="padding: 80px 0 40px 0; max-width: 1200px;">
    <h1>
        Control & <span class="accent">Risk Intelligence</span>
    </h1>
    <p style="max-width: 650px; font-size:18px;">
        Connect, analyze, and transform audit data into clear, defensible insights.
        RISKLY helps auditors cut through noise and focus on what actually matters.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# 5
with st.sidebar:
    st.header("Audit Risk Framework")

    ir = st.select_slider("Inherent Risk", ["Low", "Medium", "High"], value="High")
    cr = st.select_slider("Control Risk", ["Low", "Medium", "High"], value="Medium")

    skepticism = "Elevated" if "High" in [ir, cr] else "Standard"
    st.info(f"Professional Skepticism: {skepticism}")

# 6
st.markdown("## General Ledger Analysis")

uploaded_file = st.file_uploader("Upload a general ledger extract (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")

    df.columns = [c.strip().capitalize() for c in df.columns]

    if {"Amount", "Date"}.issubset(df.columns):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
        df.dropna(subset=["Date", "Amount"], inplace=True)

        df["round_entry_flag"] = df["Amount"].apply(lambda x: x % 100 == 0 if x != 0 else False)

        z = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
        df["outlier_flag"] = z.abs() > 2.5

        df["weekend_flag"] = df["Date"].dt.weekday >= 5

        anomalies = df[df["round_entry_flag"] | df["outlier_flag"] | df["weekend_flag"]]
        
        risk_context = {
            "total_txns": len(df),
            "total_anomalies": len(anomalies),
            "round_cnt": int(df["round_entry_flag"].sum()),
            "weekend_cnt": int(df["weekend_flag"].sum()),
            "skepticism": skepticism
        }

        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions Reviewed", len(df))
        c2.metric("Round-Dollar Entries", risk_context["round_cnt"])
        c3.metric("Weekend Activity", risk_context["weekend_cnt"])

        st.markdown("### Risk Detection & AI Analysis")
        
        col_viz, col_chat = st.columns([2, 1])

        # 7
        with col_viz:
            if not anomalies.empty:
                st.dataframe(anomalies, use_container_width=True)

                fig = px.scatter(
                    df,
                    x="Date",
                    y="Amount",
                    color="outlier_flag",
                    size=abs(df["Amount"]),
                    color_discrete_map={True: "#FF0000", False: "#334155"},
                    template="plotly_dark",
                    title="Transaction Risk Distribution"
                )

                fig.update_layout(
                    paper_bgcolor="#0B1020",
                    plot_bgcolor="#0B1020",
                    font_color="#F8FAFC",
                    title_font_size=20
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("No elevated risk indicators identified.")

        # 8
        with col_chat:
            st.markdown('<div class="section-label">FORENSIC AI ASSISTANT</div>', unsafe_allow_html=True)
            
            # REMOVED: chat_container = st.container(height=400)
            # Now messages just flow naturally without the empty box
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            
            st.markdown('<div class="section-label">INVESTIGATE:</div>', unsafe_allow_html=True)
            
            if st.button("Assess Fraud Risk Factors", use_container_width=True):
                handle_ai_query("Based on the weekend and round dollar entries, what is the fraud risk profile?", risk_context)
                st.rerun()
            
            if st.button("Draft Audit Inquiry", use_container_width=True):
                handle_ai_query("Draft a polite but firm email to the Controller asking about these anomalies.", risk_context)
                st.rerun()
                
            if st.button("Analyze Internal Controls", use_container_width=True):
                handle_ai_query("What internal control weaknesses might allow these anomalies?", risk_context)
                st.rerun()

            if prompt := st.chat_input("Ask about specific risk flags..."):
                handle_ai_query(prompt, risk_context)
                st.rerun()

    else:
        st.warning("The file must contain 'Date' and 'Amount' columns.")

