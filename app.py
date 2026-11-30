import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

# 1. Page Configuration (Must be the very first Streamlit command)
st.set_page_config(
    page_title="Data Studio · AI Analyst",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# 2. Minimalist, Theme-Adaptive CSS with Inter + JetBrains Mono
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        /* Apply Inter globally without breaking Streamlit material icons */
        html, body, [class*="css"], .stMarkdown, .stTextInput input, button {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        /* Crisp monospace pills for inline code & column names */
        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.88em !important;
            background-color: rgba(99, 102, 241, 0.14) !important;
            color: #818CF8 !important;
            padding: 0.15em 0.4em !important;
            border-radius: 5px !important;
        }

        /* Hide Streamlit default header, footer, and deploy button */
        #MainMenu, footer, header {visibility: hidden;}
        
        /* Balanced layout container */
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 820px;
        }

        /* Header & subtitle */
        h1 {
            font-weight: 700 !important;
            letter-spacing: -0.03em !important;
            margin-bottom: 0.2rem !important;
        }
        .subtitle {
            color: var(--text-color);
            opacity: 0.7;
            font-size: 1.05rem;
            margin-bottom: 2rem;
        }

        /* Theme-adaptive KPI metric cards */
        [data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.2);
            padding: 1rem 1.25rem;
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 500 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.75;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            color: var(--text-color);
        }

        /* Polished bordered container for the AI response */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.22) !important;
            border-left: 4px solid #6366F1 !important;
            border-radius: 12px !important;
            padding: 0.5rem 0.75rem !important;
            margin-top: 0.75rem;
        }

        /* Section headings inside the answer card */
        [data-testid="stVerticalBlockBorderWrapper"] h3 {
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #818CF8 !important;
            margin-top: 1rem !important;
            margin-bottom: 0.4rem !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] h3:first-of-type {
            margin-top: 0.25rem !important;
        }

        /* Markdown typography inside the answer card */
        [data-testid="stVerticalBlockBorderWrapper"] p,
        [data-testid="stVerticalBlockBorderWrapper"] li {
            font-size: 0.98rem;
            line-height: 1.68;
            color: var(--text-color);
        }
        [data-testid="stVerticalBlockBorderWrapper"] ul,
        [data-testid="stVerticalBlockBorderWrapper"] ol {
            padding-left: 1.25rem;
            margin-bottom: 0.75rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] li {
            margin-bottom: 0.4rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] strong {
            font-weight: 600;
            color: var(--text-color);
        }

        /* Subtle ghost styling for Download & Clear buttons inside the answer card */
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stDownloadButton"] button,
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stButton"] button {
            background-color: transparent !important;
            border: 1px solid rgba(128, 128, 128, 0.28) !important;
            color: var(--text-color) !important;
            font-size: 0.78rem !important;
            padding: 0.25rem 0.5rem !important;
            min-height: 0 !important;
            border-radius: 6px !important;
            opacity: 0.8;
            transition: all 0.15s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stDownloadButton"] button:hover,
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stButton"] button:hover {
            border-color: #6366F1 !important;
            color: #818CF8 !important;
            opacity: 1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Environment & API Key
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found. Please check your `.env` file.")
    st.stop()


# 4. Data Loader & State Helpers
@st.cache_data
def load_data(file) -> pd.DataFrame:
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


def clear_analysis():
    st.session_state.pop("last_response", None)
    st.session_state.pop("last_question", None)
    st.session_state["question_input"] = ""
    st.session_state["sample_pills"] = None


def sync_pill_to_input():
    selected = st.session_state.get("sample_pills")
    if selected:
        st.session_state["question_input"] = selected

# 5. LangChain Data Agent


def create_data_agent(df: pd.DataFrame):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)

    @tool
    def dataframe_overview() -> str:
        """Return the shape, column names, data types and first rows of the dataset."""
        return (
            f"Shape: {df.shape}\n"
            f"Columns:\n{df.dtypes.to_string()}\n"
            f"First rows:\n{df.head().to_string()}"
        )

    @tool
    def missing_values() -> str:
        """Show the number and percentage of missing values in each column."""
        missing = df.isnull().sum()
        percentage = (missing / len(df)) * 100
        result = pd.DataFrame(
            {"Missing values": missing, "Percentage": percentage})
        return result.to_string()

    @tool
    def column_summary(column: str) -> str:
        """Return descriptive statistics or value counts for a specified column."""
        if column not in df.columns:
            return f"Column '{column}' does not exist."
        if pd.api.types.is_numeric_dtype(df[column]):
            return df[column].describe().to_string()
        return df[column].value_counts(dropna=False).head(30).to_string()

    @tool
    def grouped_analysis(
        group_column: str, value_column: str, aggregation: str = "mean"
    ) -> str:
        """
        Analyze a column grouped by another column.
        Supported aggregations: mean, median, sum, count, min, max, value_counts.
        """
        if group_column not in df.columns:
            return f"Unknown column: {group_column}"
        if value_column not in df.columns:
            return f"Unknown column: {value_column}"

        allowed = ["mean", "median", "sum",
                   "count", "min", "max", "value_counts"]
        if aggregation not in allowed:
            return f"Choose one of: {allowed}"

        try:
            if aggregation == "value_counts":
                result = (
                    df.groupby(group_column, dropna=False)[value_column]
                    .value_counts(dropna=False)
                    .groupby(level=0, group_keys=False)
                    .head(30)
                )
            else:
                result = (
                    df.groupby(group_column, dropna=False)[value_column]
                    .agg(aggregation)
                    .sort_values(ascending=False)
                    .head(30)
                )
            return result.to_string()
        except Exception as e:
            return f"Analysis error: {e}"

    @tool
    def correlation_analysis() -> str:
        """Calculate correlations between numerical columns."""
        numeric_df = df.select_dtypes(include="number")
        if numeric_df.shape[1] < 2:
            return "Not enough numerical columns for correlation analysis."
        return numeric_df.corr().round(3).to_string()

    tools = [
        dataframe_overview,
        missing_values,
        column_summary,
        grouped_analysis,
        correlation_analysis,
    ]

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt="""
        You are an expert data analysis assistant. Analyze the uploaded pandas DataFrame using only the provided tools.

        RULES:
        - Always inspect the dataset with `dataframe_overview` first if you have not yet seen its schema.
        - Never invent, estimate, or extrapolate statistics not returned by a tool.

        FORMATTING GUIDELINES (STRICT):
        1. Structure every response into 2–3 short sections using `###` headings (e.g., `### Key Findings`, `### Breakdown`, `### Interpretation`).
        2. Present insights as concise, scannable bullet points (1–2 sentences per bullet). Avoid long narrative paragraphs.
        3. Wrap ALL column names and categorical values in single backticks (e.g., `Customer_Age`, `Churn`).
        4. Bold all key metrics, percentages, and counts (e.g., **42.3%**, **1,250 rows**).
        5. Clearly separate factual tool observations from possible analytical interpretations.
        """,
    )


# --- Header ---
st.title("✦ Data Analyst")
st.markdown(
    '<p class="subtitle">Upload a dataset and ask questions in plain English.</p>',
    unsafe_allow_html=True,
)

# --- File Upload ---
uploaded_file = st.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    df = load_data(uploaded_file)

    # Top KPI Strip
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", f"{df.shape[1]}")
    missing_pct = (df.isnull().sum().sum() / df.size) * 100
    col3.metric("Missing Data", f"{missing_pct:.1f}%")

    st.write("")  # Vertical breathing room

    # Workspace Tabs
    tab_ask, tab_data, tab_trace = st.tabs(
        ["✦ Ask AI", "⊞ Data Preview", "⚙ Agent Trace"]
    )

    with tab_data:
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)

    with tab_ask:
        # Quick-select sample prompts for smooth demos
        sample_prompts = [
            "Summarize the key patterns in this dataset",
            "Which columns have missing values?",
            "Show the strongest correlations",
        ]
        st.pills(
            "Suggested questions",
            sample_prompts,
            key="sample_pills",
            on_change=sync_pill_to_input,
            label_visibility="collapsed",
        )

        # Prompt input bar
        with st.form("analysis_form", border=False):
            input_col, btn_col = st.columns([5, 1])
            with input_col:
                question = st.text_input(
                    "Question",
                    key="question_input",
                    placeholder="Ask anything about your dataset...",
                    label_visibility="collapsed",
                )
            with btn_col:
                submitted = st.form_submit_button(
                    "Analyze", type="primary", use_container_width=True
                )

        if submitted and question:
            st.session_state["last_question"] = question
            agent = create_data_agent(df)

            with st.status("Analyzing dataset...", expanded=False) as status:
                try:
                    response = agent.invoke(
                        {"messages": [{"role": "user", "content": question}]}
                    )
                    st.session_state["last_response"] = response
                    status.update(
                        label="Analysis complete", state="complete", expanded=False
                    )
                except Exception as e:
                    status.update(label="Analysis failed", state="error")
                    st.error(f"An error occurred: {e}")

        # Render latest answer cleanly with download & reset controls
        if "last_response" in st.session_state:
            answer = st.session_state["last_response"]["messages"][-1].content
            last_question = st.session_state.get(
                "last_question", "Dataset Analysis")

            with st.container(border=True):
                header_col, dl_col, clear_col = st.columns(
                    [4.2, 0.9, 0.9], vertical_alignment="center"
                )
                with header_col:
                    st.caption("✦ INSIGHTS")
                with dl_col:
                    report_md = (
                        f"# AI Data Analysis\n\n"
                        f"**Question:** {last_question}\n\n"
                        f"{answer}"
                    )
                    st.download_button(
                        label="↓ .md",
                        data=report_md,
                        file_name="ai_analysis_report.md",
                        mime="text/markdown",
                        help="Download insights as Markdown",
                        use_container_width=True,
                    )
                with clear_col:
                    st.button(
                        "✕ Clear",
                        on_click=clear_analysis,
                        help="Clear current analysis",
                        use_container_width=True,
                    )

                st.markdown(answer)

                with st.expander("Copy raw Markdown"):
                    st.code(answer, language="markdown")

    with tab_trace:
        if "last_response" not in st.session_state:
            st.caption("Run an analysis to inspect the agent's tool calls.")
        else:
            for i, message in enumerate(st.session_state["last_response"]["messages"]):
                msg_type = type(message).__name__
                with st.container(border=True):
                    st.caption(f"Step {i + 1} · {msg_type}")
                    if getattr(message, "tool_calls", None):
                        st.json(message.tool_calls)
                    if message.content:
                        st.markdown(message.content)
