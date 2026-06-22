#AI COPOILOT SECTION --IMPLEMENTATION


import streamlit as st
import pandas as pd
import plotly.express as px
import google.generativeai as genai
from dotenv import load_dotenv
from fpdf import FPDF
import os
import numpy as np
import re

# ==========================================
# CONFIG
# ==========================================
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="DataAnalyst AI Copilot",
    layout="wide"
)

# ==========================================
# SESSION MEMORY
# ==========================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ==========================================
# GEMINI SETUP
# ==========================================
model = None

if API_KEY:
    try:
        genai.configure(api_key=API_KEY)
        model = genai.GenerativeModel("gemini-2.5-flash")
    except:
        model = None

# ==========================================
# STYLING
# ==========================================
st.markdown("""
<style>
html, body {
    font-family: Segoe UI;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HELPERS
# ==========================================
def format_number(x):
    if isinstance(x, (int, float, np.integer, np.floating)):
        if abs(x) >= 1_000_000_000:
            return f"{x/1_000_000_000:.2f}B"
        elif abs(x) >= 1_000_000:
            return f"{x/1_000_000:.2f}M"
        elif abs(x) >= 1_000:
            return f"{x/1_000:.2f}K"
        return round(float(x), 2)
    return x


def auto_convert_dates(df):
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def safe_gemini(prompt):
    if not model:
        return None, "API unavailable"

    try:
        response = model.generate_content(prompt)
        return response.text, None

    except Exception as e:
        txt = str(e).lower()

        if "quota" in txt or "rate" in txt or "429" in txt:
            return None, "Rate limit reached. Use analytics or visualization meanwhile."

        return None, "Temporary API issue"


def create_summary(df):
    summary = {
        "rows": df.shape[0],
        "columns": len(df.columns),
        "column_names": df.columns.tolist()
    }

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if numeric_cols:
        summary["key_metrics"] = {}

        for col in numeric_cols[:4]:
            summary["key_metrics"][col] = {
                "mean": round(df[col].mean(), 2),
                "max": round(df[col].max(), 2),
                "min": round(df[col].min(), 2),
                "sum": round(df[col].sum(), 2)
            }

    return summary


def generate_pdf(summary, insights="", recommendations=""):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", size=16)
    pdf.cell(200, 10, txt="DataAnalyst AI Copilot Report", ln=True)

    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 10, f"Dataset Summary:\n{summary}")
    pdf.multi_cell(0, 10, f"\nInsights:\n{insights}")
    pdf.multi_cell(0, 10, f"\nRecommendations:\n{recommendations}")

    pdf.output("report.pdf")


def generate_chart_context(group_by, measure_col, agg_func):
    group_label = group_by.replace("_", " ").title()
    measure_label = measure_col.replace("_", " ").title()

    if group_by.lower() == "month":
        title = f"Month-wise {measure_label} Analysis"
        subtitle = f"Tracks {measure_label.lower()} performance across months"

    elif group_by.lower() == "year":
        title = f"Year-wise {measure_label} Analysis"
        subtitle = f"Tracks yearly {measure_label.lower()} trends"

    elif group_by.lower() == "week":
        title = f"Week-wise {measure_label} Analysis"
        subtitle = f"Tracks weekly {measure_label.lower()} trends"

    elif group_by.lower() == "quarter":
        title = f"Quarter-wise {measure_label} Analysis"
        subtitle = f"Tracks quarterly {measure_label.lower()} trends"

    else:
        title = f"{group_label} by {measure_label}"
        subtitle = f"Shows {agg_func} of {measure_label.lower()} grouped by {group_label.lower()}"

    return title, subtitle


# ==========================================
# QUERY ENGINE
# ==========================================
def parse_query(question, df):
    q = question.lower()

    operations = {
        "top": "sum",
        "total": "sum",
        "sum": "sum",
        "average": "mean",
        "avg": "mean",
        "count": "count",
        "min": "min",
        "max": "max"
    }

    operation = None
    for key in operations:
        if key in q:
            operation = operations[key]
            break

    measure = None
    for col in df.select_dtypes(include="number").columns:
        if col.lower() in q:
            measure = col
            break

    if measure is None and "sales" in df.columns:
        measure = "sales"

    dimension = None
    for col in df.columns:
        if col.lower() in q:
            dimension = col
            break

    top_n = 10
    match = re.search(r"top\s+(\d+)", q)
    if match:
        top_n = int(match.group(1))

    return operation, measure, dimension, top_n


def execute_query(df, operation, measure, dimension, top_n):
    if measure is None:
        return None

    if dimension:
        grouped = df.groupby(dimension)[measure]
    else:
        grouped = df[measure]

    if operation == "sum":
        result = grouped.sum()
    elif operation == "mean":
        result = grouped.mean()
    elif operation == "count":
        result = grouped.count()
    elif operation == "min":
        result = grouped.min()
    elif operation == "max":
        result = grouped.max()
    else:
        return None

    if isinstance(result, pd.Series):
        result = result.sort_values(ascending=False).head(top_n)

    return result


# ==========================================
# UI
# ==========================================
st.title("DataAnalyst AI Copilot")
st.caption("Smart Analytics • Interactive Insights • AI Decisions")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV / Excel",
    type=["csv", "xlsx"]
)

if uploaded_file:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    df = auto_convert_dates(df)

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()

    quality_score = round(
        ((total_cells - missing_cells) / total_cells) * 100,
        2
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview",
        "Dataset Analysis",
        "Visualization Studio",
        "AI Copilot"
    ])

    with tab1:
        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Rows", format_number(df.shape[0]))
        c2.metric("Columns", format_number(df.shape[1]))
        c3.metric("Missing", format_number(missing_cells))
        c4.metric("Duplicates", format_number(df.duplicated().sum()))
        c5.metric("Quality", f"{quality_score}%")

        st.progress(int(quality_score))
        st.dataframe(df.head())

    with tab2:
        st.subheader("Dataset Analysis")
        st.dataframe(df.dtypes.astype(str))
        st.dataframe(df.describe(include="all"))

    with tab3:
        st.subheader("Visualization Studio")

        chart_type = st.selectbox(
            "Chart Type",
            ["Bar", "Line", "Pie", "Scatter"]
        )

        group_options = df.columns.tolist() + ["Month", "Year", "Week", "Quarter"]

        group_by = st.selectbox("Group By", group_options)
        measure_col = st.selectbox("Measure", numeric_cols)

        agg_func = st.selectbox(
            "Aggregation",
            ["sum", "mean", "count", "min", "max"]
        )

        sort_order = st.radio(
            "Sort Order",
            ["Descending", "Ascending"]
        )

        top_n = st.slider("Top N", 5, 50, 10)

        if group_by in ["Month", "Year", "Week", "Quarter"]:
            date_col = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])][0]

            temp = df.copy()

            if group_by == "Month":
                temp["Dimension"] = temp[date_col].dt.month_name()
                temp["Sort"] = temp[date_col].dt.month

            elif group_by == "Year":
                temp["Dimension"] = temp[date_col].dt.year
                temp["Sort"] = temp["Dimension"]

            elif group_by == "Week":
                temp["Dimension"] = temp[date_col].dt.isocalendar().week
                temp["Sort"] = temp["Dimension"]

            else:
                temp["Dimension"] = "Q" + temp[date_col].dt.quarter.astype(str)
                temp["Sort"] = temp[date_col].dt.quarter

            grouped = temp.groupby(
                ["Sort", "Dimension"]
            )[measure_col]

            if agg_func == "sum":
                result = grouped.sum()
            elif agg_func == "mean":
                result = grouped.mean()
            elif agg_func == "count":
                result = grouped.count()
            elif agg_func == "min":
                result = grouped.min()
            else:
                result = grouped.max()

            result = result.reset_index().sort_values("Sort")
            plot_df = result[["Dimension", measure_col]]
            plot_df.columns = ["Dimension", "Value"]

        else:
            grouped = df.groupby(group_by)[measure_col]

            if agg_func == "sum":
                result = grouped.sum()
            elif agg_func == "mean":
                result = grouped.mean()
            elif agg_func == "count":
                result = grouped.count()
            elif agg_func == "min":
                result = grouped.min()
            else:
                result = grouped.max()

            result = result.sort_values(
                ascending=(sort_order == "Ascending")
            ).head(top_n)

            plot_df = result.rename("Value").reset_index()
            plot_df.columns = ["Dimension", "Value"]

        chart_title, chart_subtitle = generate_chart_context(
            group_by,
            measure_col,
            agg_func
        )

        st.markdown(f"### {chart_title}")
        st.caption(chart_subtitle)

        st.dataframe(plot_df)

        if chart_type == "Bar":
            fig = px.bar(plot_df, x="Dimension", y="Value")

        elif chart_type == "Line":
            fig = px.line(plot_df, x="Dimension", y="Value")

        elif chart_type == "Pie":
            fig = px.pie(plot_df, names="Dimension", values="Value")

        else:
            fig = px.scatter(plot_df, x="Dimension", y="Value")

        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        summary = create_summary(df)

        if st.button("Generate Insights"):
            prompt = f"""
            Dataset Summary:
            {summary}

            Generate 3 concise business insights.
            """
            response, error = safe_gemini(prompt)

            if error:
                st.error(error)
            else:
                st.markdown(response)

        if st.button("Generate Recommendations"):
            prompt = f"""
            Dataset Summary:
            {summary}

            Generate 3 concise business recommendations.
            """
            response, error = safe_gemini(prompt)

            if error:
                st.error(error)
            else:
                st.markdown(response)

        question = st.text_input("Ask your data...")

        if st.button("Analyze"):
            st.session_state.chat_history.append(question)
            st.session_state.chat_history = st.session_state.chat_history[-5:]

            operation, measure, dimension, top_n = parse_query(
                question,
                df
            )

            result = execute_query(
                df,
                operation,
                measure,
                dimension,
                top_n
            )

            if result is not None:

                st.markdown("### AI Response")

                if isinstance(result, pd.Series):
                    output_df = result.rename("Value").reset_index()

                    if len(output_df.columns) >= 2:
                        output_df.columns = ["Dimension", "Value"]

                    output_df["Value"] = output_df["Value"].apply(format_number)

                    st.dataframe(output_df)

                else:
                    st.metric("Result", format_number(result))

            else:
                prompt = f"""
                Dataset Summary:
                {summary}

                Chat Memory:
                {st.session_state.chat_history}

                Question:
                {question}

                Give concise answer in 25 words max.
                """

                answer, error = safe_gemini(prompt)

                if error:
                    st.error(error)
                else:
                    st.info(answer)

        if st.button("Download PDF Report"):
            generate_pdf(summary)

            with open("report.pdf", "rb") as file:
                st.download_button(
                    "Download Report",
                    file,
                    file_name="business_report.pdf"
                )

else:
    st.info("Upload your dataset to start.")