
import streamlit as st
import pandas as pd

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found. Check your .env file.")

st.title("AI Data Analysis Assistant")

uploaded_file = st.file_uploader(
    "Choose a file",
    type=["csv", "xlsx"]
)


def create_data_agent(df):

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key
    )

    # Tool 1: General information about the dataset
    @tool
    def dataframe_overview() -> str:
        """Return the shape, column names, data types and first rows of the dataset."""
        return (
            f"Shape: {df.shape}\n"
            f"Columns:\n{df.dtypes.to_string()}\n"
            f"First rows:\n{df.head().to_string()}"
        )

    # Tool 2: Missing values
    @tool
    def missing_values() -> str:
        """Show the number and percentage of missing values in each column."""
        missing = df.isnull().sum()
        percentage = (missing / len(df)) * 100

        result = pd.DataFrame({
            "Missing values": missing,
            "Percentage": percentage
        })

        return result.to_string()

    # Tool 3: Analyse an individual column
    @tool
    def column_summary(column: str) -> str:
        """Return descriptive statistics or value counts for a specified column."""
        if column not in df.columns:
            return f"Column '{column}' does not exist."

        if pd.api.types.is_numeric_dtype(df[column]):
            return df[column].describe().to_string()

        return df[column].value_counts(dropna=False).head(30).to_string()

    # Tool 4: Grouped analysis
    @tool
    def grouped_analysis(
        group_column: str,
        value_column: str,
        aggregation: str = "mean"
    ) -> str:
        """
        Analyze a column grouped by another column.

    Supported aggregations:
    mean, median, sum, count, min, max, value_counts.

    Use value_counts to count the frequency of each
    individual value within each group.
        """
        if group_column not in df.columns:
            return f"Unknown column: {group_column}"

        if value_column not in df.columns:
            return f"Unknown column: {value_column}"

        allowed = [
            "mean", "median", "sum",
            "count", "min", "max", "value_counts"
        ]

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

    # Tool 5: Correlations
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
        correlation_analysis
    ]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="""
        You are a data analysis assistant.

        Analyse the uploaded pandas DataFrame using the available tools.

        Always inspect the dataset before performing unfamiliar analyses.
        Use the appropriate tools to answer questions.
        Do not invent statistics or results.
        Explain your findings clearly and distinguish observations
        from possible interpretations.
        """
    )

    return agent


if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    else:
        df = pd.read_excel(uploaded_file)

    file_path = uploaded_file.name

    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())

    st.write("First 5 rows of the uploaded file:")
    st.dataframe(df.head())

    st.write("Ask a question about your data")

    with st.form("analysis_form"):
        question = st.text_input("Enter your question")
        submitted = st.form_submit_button("Analyze")

    if submitted and question:

        agent = create_data_agent(df)

        with st.spinner("Analyzing..."):

            try:
                response = agent.invoke({
                    "messages": [
                        {"role": "user", "content": question}
                    ]
                })

                # Display the interaction history
                with st.expander("Inspect agent interaction"):

                    for i, message in enumerate(response["messages"]):

                        st.markdown(
                            f"### Message {i + 1}: {type(message).__name__}")

                        # Show tool calls requested by the LLM
                        if getattr(message, "tool_calls", None):
                            st.write("LLM requests these tool calls:")
                            st.json(message.tool_calls)

                        # Show tool results or message content
                        if message.content:
                            st.write("Message content:")
                            st.write(message.content)

                        # Show which tool produced the result
                        if getattr(message, "name", None):
                            st.caption(f"Tool: {message.name}")

                answer = response["messages"][-1].content

                st.write("Answer:")
                st.write(answer)

            except Exception as e:
                st.error(f"An error occurred: {e}")
