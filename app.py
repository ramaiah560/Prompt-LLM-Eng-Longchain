import os
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables
load_dotenv()

# Universal prompt imports from LangChain
try:
    from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
except ImportError:
    from langchain.prompts import PromptTemplate, FewShotPromptTemplate

# Configure page settings
st.set_page_config(
    page_title="Prompt Engineering with LangChain",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
    }
    .metric-card {
        background: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


def extract_text(response) -> str:
    """Extract clean text from chat model or string output."""
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, list):
            parts = [c.get("text", "") for c in content if isinstance(c, dict) and "text" in c]
            return "".join(parts).strip() if parts else str(content).strip()
        return str(content).strip()
    return str(response).strip()


# ==========================================
# Sidebar Configuration
# ==========================================
with st.sidebar:
    st.title("⚙️ LLM Configuration")
    
    env_gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    env_openai_key = os.environ.get("OPENAI_API_KEY") or ""

    provider = st.radio(
        "Select Provider",
        options=["Google Gemini", "OpenAI"],
        index=0 if env_gemini_key else 1
    )

    if provider == "Google Gemini":
        api_key = st.text_input(
            "Gemini API Key",
            value=env_gemini_key,
            type="password",
            help="Loaded automatically from your .env file or enter a new one"
        )
        model_name = st.selectbox(
            "Model",
            options=["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"],
            index=0,
            help="gemini-3.5-flash-lite is optimized for speed and reliability"
        )
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            value=env_openai_key,
            type="password",
            help="Enter your OpenAI API key (sk-...)"
        )
        model_name = st.selectbox(
            "Model",
            options=["gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o"],
            index=0
        )

    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.05)

    if api_key:
        st.success(f"🟢 Connected to {provider}")
    else:
        st.warning("⚠️ No API key set. Running in preview/formatting mode.")

    st.markdown("---")
    st.markdown("### 📚 About This Project")
    st.markdown("""
    Interactive playground for **Prompt Engineering** patterns:
    - **PromptTemplate**: Dynamic single/multi-variable templating.
    - **FewShotPromptTemplate**: In-context learning via structured examples.
    - **LCEL Runnables**: Modern `prompt | llm` architecture.
    """)


def get_llm():
    """Build LangChain LLM instance from sidebar settings."""
    if not api_key:
        return None
    try:
        if provider == "Google Gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature
            )
        else:
            from langchain_openai import OpenAI
            return OpenAI(model_name=model_name, openai_api_key=api_key, temperature=temperature)
    except Exception as e:
        st.error(f"Error initializing model: {e}")
        return None


# ==========================================
# Main App Header
# ==========================================
st.markdown('<div class="main-header">⚡ Prompt Engineering with LangChain</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Interactive web dashboard for testing and exploring Prompt Templates and LLM Chains.</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "💼 1. Financial Advisor",
    "🌐 2. Language Translator",
    "🔄 3. Few-Shot Antonyms",
    "🧪 4. Custom Playground"
])

# ==========================================
# Tab 1: Financial Advisor (PromptTemplate)
# ==========================================
with tab1:
    st.subheader("Single-Variable Persona PromptTemplate")
    st.write("Demonstrates how a single variable `{financial_concept}` is injected into a persona-driven system prompt.")

    col1, col2 = st.columns([1, 1])

    with col1:
        preset_concepts = ["GDP", "Income Tax", "Compound Interest", "Inflation", "Cryptocurrency", "Mutual Funds", "Custom"]
        selected_concept = st.selectbox("Choose a financial concept", options=preset_concepts, index=0)

        if selected_concept == "Custom":
            concept_input = st.text_input("Enter your concept", value="Roth IRA")
        else:
            concept_input = selected_concept

        persona_tone = st.selectbox(
            "Advisor Tone",
            options=[
                "Friendly and simple with real-world analogies",
                "Concise and technical for an investor",
                "Step-by-step beginner friendly guide"
            ]
        )

        template_text = f"""I want you to act as an acting financial advisor for people.
Tone: {persona_tone}.
In an easy way, explain the basics of {{financial_concept}}."""

        prompt = PromptTemplate(
            input_variables=['financial_concept'],
            template=template_text
        )

        formatted_prompt = prompt.format(financial_concept=concept_input)

        with st.expander("🔍 View Prompt Template", expanded=False):
            st.code(template_text, language="text")
            st.caption("Formatted Prompt Sent to Model:")
            st.code(formatted_prompt, language="text")

        run_advisor = st.button("Generate Financial Advice", type="primary", key="btn_advisor")

    with col2:
        st.markdown("#### 💡 Output")
        if run_advisor:
            llm = get_llm()
            if llm:
                with st.spinner("Consulting Financial Advisor LLM..."):
                    try:
                        chain = prompt | llm
                        response = chain.invoke({'financial_concept': concept_input})
                        st.markdown(extract_text(response))
                    except Exception as e:
                        st.error(f"Execution Error: {e}")
            else:
                st.info("Formatted Prompt Preview (Enter an API key in the sidebar to generate response):")
                st.code(formatted_prompt)


# ==========================================
# Tab 2: Language Translator
# ==========================================
with tab2:
    st.subheader("Multi-Variable PromptTemplate")
    st.write("Demonstrates templating with multiple dynamic variables: `{sentence}` and `{target_language}`.")

    col1, col2 = st.columns([1, 1])

    with col1:
        sentence_input = st.text_input("Sentence to Translate", value="Hello How are you")
        target_lang = st.selectbox(
            "Target Language",
            options=["Hindi", "Spanish", "French", "German", "Japanese", "Mandarin", "Italian", "Russian"]
        )

        translation_template = "In an easy way translate the following sentence '{sentence}' into {target_language}. Also provide phonetic pronunciation if applicable."

        lang_prompt = PromptTemplate(
            input_variables=["sentence", "target_language"],
            template=translation_template
        )

        formatted_translation = lang_prompt.format(sentence=sentence_input, target_language=target_lang)

        with st.expander("🔍 View Prompt Template", expanded=False):
            st.code(translation_template, language="text")
            st.caption("Formatted Prompt Sent to Model:")
            st.code(formatted_translation, language="text")

        run_translation = st.button("Translate Sentence", type="primary", key="btn_translate")

    with col2:
        st.markdown("#### 💡 Translation Output")
        if run_translation:
            llm = get_llm()
            if llm:
                with st.spinner(f"Translating to {target_lang}..."):
                    try:
                        chain = lang_prompt | llm
                        response = chain.invoke({"sentence": sentence_input, "target_language": target_lang})
                        st.markdown(extract_text(response))
                    except Exception as e:
                        st.error(f"Translation Error: {e}")
            else:
                st.info("Formatted Prompt Preview:")
                st.code(formatted_translation)


# ==========================================
# Tab 3: Few-Shot Antonym Generator
# ==========================================
with tab3:
    st.subheader("FewShotPromptTemplate (In-Context Learning)")
    st.write("Guides the LLM's response pattern by demonstrating examples before giving the test input.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Few-Shot Examples Provided to Model:**")
        examples = [
            {"word": "happy", "antonym": "sad"},
            {"word": "tall", "antonym": "short"},
            {"word": "hot", "antonym": "cold"},
            {"word": "fast", "antonym": "slow"}
        ]
        st.table(examples)

        input_word = st.text_input("Enter a word to find its antonym", value="big")

        example_formatter = """Word: {word}\nAntonym: {antonym}\n"""
        example_prompt = PromptTemplate(
            input_variables=["word", "antonym"],
            template=example_formatter
        )

        few_shot_prompt = FewShotPromptTemplate(
            examples=examples,
            example_prompt=example_prompt,
            prefix="Give the antonym of every input.\n",
            suffix="Word: {input}\nAntonym: ",
            input_variables=["input"],
            example_separator="\n"
        )

        formatted_few_shot = few_shot_prompt.format(input=input_word)

        with st.expander("🔍 View Formatted Few-Shot Prompt", expanded=False):
            st.code(formatted_few_shot, language="text")

        run_few_shot = st.button("Find Antonym", type="primary", key="btn_fewshot")

    with col2:
        st.markdown("#### 💡 Antonym Output")
        if run_few_shot:
            llm = get_llm()
            if llm:
                with st.spinner("Finding antonym..."):
                    try:
                        chain = few_shot_prompt | llm
                        response = chain.invoke({"input": input_word})
                        antonym = extract_text(response)
                        st.success(f"**Word:** `{input_word}`  👉  **Antonym:** `{antonym}`")
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.info("Formatted Prompt Preview:")
                st.code(formatted_few_shot)


# ==========================================
# Tab 4: Custom Playground
# ==========================================
with tab4:
    st.subheader("Custom Prompt Playground")
    st.write("Create your own PromptTemplate with any custom variables.")

    custom_template = st.text_area(
        "Prompt Template (use {variable_name} for variables)",
        value="Write a {style} poem about {topic} in {lines} lines.",
        height=100
    )

    c_col1, c_col2, c_col3 = st.columns(3)
    with c_col1:
        var_style = st.text_input("style", value="humorous")
    with c_col2:
        var_topic = st.text_input("topic", value="Python programming")
    with c_col3:
        var_lines = st.text_input("lines", value="4")

    try:
        c_prompt = PromptTemplate.from_template(custom_template)
        c_formatted = c_prompt.format(style=var_style, topic=var_topic, lines=var_lines)

        st.caption("Formatted Prompt Preview:")
        st.code(c_formatted, language="text")

        if st.button("Generate Output", type="primary", key="btn_custom"):
            llm = get_llm()
            if llm:
                with st.spinner("Generating custom response..."):
                    c_chain = c_prompt | llm
                    c_res = c_chain.invoke({"style": var_style, "topic": var_topic, "lines": var_lines})
                    st.markdown("### Result:")
                    st.markdown(extract_text(c_res))
            else:
                st.warning("Please configure an API key in the sidebar.")
    except Exception as e:
        st.error(f"Template Syntax Error: {e}")
