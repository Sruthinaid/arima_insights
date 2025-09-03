import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import google.generativeai as genai
import plotly.graph_objects as go

# ---------------------------
# Configure Gemini API
# ---------------------------
genai.configure(api_key="AIzaSyD-AmJUKHhdAA5MBTFt72S0NkYrubJesRY")  # replace with your key

# ---------------------------
# Streamlit Page Config
# ---------------------------
st.set_page_config(page_title="ARIMA Forecast with AI Insights", layout="wide")
st.title("📊 ARIMA Forecasting with AI-Generated Business Insights")

# ---------------------------
# Cached ARIMA fit
# ---------------------------
@st.cache_data(show_spinner=False)
def fit_arima(train_series, order):
    model = ARIMA(train_series, order=order)
    return model.fit()

# ---------------------------
# File Upload
# ---------------------------
uploaded_file = st.file_uploader("Upload your sales dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        # ---------------------------
        # Auto-detect Date Column
        # ---------------------------
        date_col = None
        for col in df.columns:
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                non_na_ratio = converted.notna().sum() / len(converted)
                if non_na_ratio > 0.8:  # >80% values can be parsed as dates
                    date_col = col
                    df[col] = converted
                    break
            except:
                continue

        if date_col is None:
            st.error("❌ Could not detect a date column automatically.")
            st.stop()

        df = df.dropna(subset=[date_col])
        df.set_index(date_col, inplace=True)

        # ---------------------------
        # Auto-detect Sales Column
        # ---------------------------
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) == 0:
            st.error("❌ No numeric column found for sales automatically.")
            st.stop()

        sales_col = df[numeric_cols].var().idxmax()

        # ---------------------------
        # Forecast Input + Options
        # ---------------------------
        st.subheader("🔮 ARIMA Forecast")
        forecast_steps = st.number_input(
            "Enter forecast horizon (days)",
            min_value=1, max_value=365, value=30, step=1
        )

        # --- User Options ---
        st.markdown("### 📝 Select Insights to Generate")
        opt_bullets = st.checkbox("Pointed Insights", value=True)
        opt_report = st.checkbox("Final Report", value=True)

        proceed = st.button("🚀 Proceed", disabled=not (opt_bullets or opt_report))

        if proceed:
            # ---------------------------
            # Transform & Smooth Data
            # ---------------------------
            df['sales_log'] = np.log(df[sales_col].clip(lower=1))
            df['sales_smooth'] = df['sales_log'].rolling(window=3, min_periods=1).mean()

            # ---------------------------
            # Fit ARIMA & Forecast
            # ---------------------------
            arima_order = (5, 1, 0)
            model_fit = fit_arima(df['sales_smooth'], arima_order)

            forecast_log = model_fit.forecast(steps=int(forecast_steps))
            forecast = np.exp(forecast_log)

            forecast_df = pd.DataFrame({
                "date": pd.date_range(start=df.index[-1] + pd.Timedelta(days=1),
                                      periods=int(forecast_steps), freq="D"),
                "forecast": forecast.values
            })

            # ---------------------------
            # Confidence Score (Row-wise)
            # ---------------------------
            st.subheader("📈 Forecast Confidence & Comparison")
            train_size = int(len(df) * 0.9)
            train, test = df['sales_smooth'].iloc[:train_size], df['sales_smooth'].iloc[train_size:]

            if len(test) == 0:
                st.warning("⚠️ Dataset too small for confidence calculation")
            else:
                test_forecast_log = model_fit.forecast(steps=len(test))
                test_forecast = np.exp(test_forecast_log)
                test_actual = df[sales_col].iloc[train_size:]

                row_confidence = 100 - (abs(test_actual.values - test_forecast.values) / test_actual.values * 100)
                row_confidence = np.clip(row_confidence, 0, 100)

                compare_df = pd.DataFrame({
                    "Actual Sales": test_actual.values,
                    "Forecasted Sales": test_forecast.values,
                    "Confidence (%)": row_confidence
                }, index=test_actual.index)

                # --- Confidence Score + Custom Plot Side by Side ---
                col1, col2 = st.columns([1, 3])
                with col1:
                    avg_confidence = compare_df["Confidence (%)"].mean()
                    st.metric("✅ Avg Confidence Score", f"{avg_confidence:.2f}%")
                with col2:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=compare_df.index, y=compare_df["Actual Sales"],
                                             mode='lines+markers', name="Actual Sales", line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=compare_df.index, y=compare_df["Forecasted Sales"],
                                             mode='lines+markers', name="Forecasted Sales", line=dict(color='orange')))
                    fig.update_layout(title="Actual vs Forecasted Sales (Backtest)", 
                                      xaxis=dict(title="Date"),
                                      yaxis=dict(title="Sales"), 
                                      legend=dict(orientation="h", y=-0.2))
                    st.plotly_chart(fig, use_container_width=True)

                with st.expander("🔍 View Actual vs Forecasted Values with Confidence"):
                    st.dataframe(compare_df.style.format({
                        "Actual Sales": "{:.2f}",
                        "Forecasted Sales": "{:.2f}",
                        "Confidence (%)": "{:.2f}"
                    }))

            # ---------------------------
            # Future Forecast Section (Zoomed)
            # ---------------------------
            st.subheader("📅 Future Forecasted Sales")

            # Show forecast table
            st.dataframe(
                forecast_df.style.format({
                    "date": lambda t: t.strftime("%Y-%m-%d"),
                    "forecast": "{:.2f}"
                })
            )

            # Focus only on last N years/months
            history_days = 90  # last 90 days for context
            history_cutoff = df.index[-1] - pd.Timedelta(days=history_days)
            df_recent = df[df.index >= history_cutoff]

            # Plot recent history + forecast
            fig_future = go.Figure()
            fig_future.add_trace(go.Scatter(
                x=df_recent.index, y=df_recent[sales_col],
                mode='lines+markers', name="Recent Sales", line=dict(color='blue')
            ))
            fig_future.add_trace(go.Scatter(
                x=forecast_df["date"], y=forecast_df["forecast"],
                mode='lines+markers', name="Future Forecast",
                line=dict(color='orange', width=3, dash='dot')
            ))

            # Add shaded area to highlight forecast period
            fig_future.add_vrect(
                x0=forecast_df["date"].min(), x1=forecast_df["date"].max(),
                fillcolor="orange", opacity=0.1, line_width=0
            )

            fig_future.update_layout(
                title="Recent Sales vs Future Forecast",
                xaxis=dict(title="Date"),
                yaxis=dict(title="Sales"),
                legend=dict(orientation="h", y=-0.2)
            )

            st.plotly_chart(fig_future, use_container_width=True)

            # ---------------------------
            # AI-Generated Insights (Human-like, Future-focused)
            # ---------------------------
            st.subheader("💡 AI-Generated Business Insights")

            avg_forecast = forecast_df['forecast'].mean()
            max_forecast = forecast_df['forecast'].max()
            min_forecast = forecast_df['forecast'].min()
            trend = "going up" if forecast_df['forecast'].iloc[-1] > forecast_df['forecast'].iloc[0] else "going down"
            last_actual = df[sales_col].iloc[-1]

            prompt = f"""
            You are a friendly business advisor. Look at the FUTURE forecasted sales and give advice in simple, human language.

            Forecast horizon: {forecast_steps} days
            Last actual sales: {last_actual:.2f}
            Average forecasted sales: {avg_forecast:.2f}
            Highest forecasted sales: {max_forecast:.2f}
            Lowest forecasted sales: {min_forecast:.2f}
            Overall trend: {trend}

            Speak casually and practically, like you're guiding a shop owner. 
            Keep it short and clear.

            Format exactly like this:
            📈 Opportunity: (1 short line, what looks good)
            ⚠️ Risk: (1 short line, what to be careful about)
            💡 Recommendation: (1 short line, what action to take)
            📑 Final Report: (2–3 lines, easy to read summary for planning ahead)
            """

            model_ai = genai.GenerativeModel("gemini-1.5-flash")
            response = model_ai.generate_content(prompt)

            if response and response.text:
                text = response.text.strip()
                text = text.replace("📈", "\n📈").replace("⚠️", "\n⚠️").replace("💡", "\n💡").replace("📑", "\n📑")
                lines = [line.strip() for line in text.split("\n") if line.strip()]

                if opt_bullets:
                    st.markdown("**🔹 Key Insights:**")
                    for line in lines:
                        if line.startswith(("📈", "⚠️", "💡")):
                            st.markdown(line)

                if opt_report:
                    report = [line for line in lines if line.startswith("📑")]
                    if report:
                        st.markdown("---")
                        st.markdown("📑 **Final Report:**")
                        st.info("\n".join(report))
            else:
                st.warning("⚠️ AI did not return a response.")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
