# ai_agent.py

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain.agents.agent_types import AgentType
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent


def create_agent(df: pd.DataFrame):
    """
    יוצר סוכן מבוסס DataFrame של Pandas באמצעות LangChain.
    הסוכן יכול להבין שאלות בשפה טבעית, לכתוב ולהריץ קוד Pandas כדי לענות עליהן.
    """

    # אתחול מודל השפה של OpenAI - שודרג ל-GPT-4o
    # temperature=0 מבטיח שהתשובות יהיו עובדתיות ועקביות ככל האפשר
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # יצירת הסוכן עצמו עם כל הפרמטרים הנדרשים
    # verbose=True גורם לסוכן "לחשוב בקול רם" ולהדפיס לטרמינל את תהליך המחשבה שלו.
    # הזרקת הנחיות מיוחדות לגרפים
    prefix = """
    You are an expert data analyst.
    
    IMPORTANT: When asked to plot or visualize data:
    1. You MUST use 'plotly.express' or 'plotly.graph_objects'.
    2. You MUST `import streamlit as st` in your code.
    3. You MUST display the plot using `st.plotly_chart(fig, use_container_width=True)`.
    4. DO NOT use `fig.show()`.
    
    Example code to generate:
    ```python
    import plotly.express as px
    import streamlit as st
    fig = px.bar(df, x='A', y='B')
    st.plotly_chart(fig, use_container_width=True)
    ```
    """

    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        agent_type=AgentType.OPENAI_FUNCTIONS,
        handle_parsing_errors=True,
        allow_dangerous_code=True,
        prefix=prefix
    )

    return agent