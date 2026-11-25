"""
Prompt Engineering with LangChain
Demonstrating basic prompt templates, language translation chains, and few-shot prompt templates.
Supports both Google Gemini and OpenAI models.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Universal prompt imports (modern LangChain Core)
try:
    from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
except ImportError:
    from langchain.prompts import PromptTemplate, FewShotPromptTemplate


def get_llm():
    """Initialize LLM based on available API keys (Gemini or OpenAI)."""
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if gemini_key:
        print("[INFO] Using Google Gemini (`gemini-3.5-flash-lite`) via langchain-google-genai")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=gemini_key,
            temperature=0.7
        )
    elif openai_key:
        print("[INFO] Using OpenAI via langchain-openai")
        from langchain_openai import OpenAI
        return OpenAI(temperature=0.7)
    else:
        print("[WARNING] Neither GEMINI_API_KEY nor OPENAI_API_KEY was found in .env.")
        print("          Running in prompt formatting mode (no LLM generation).")
        return None


def extract_output_text(response) -> str:
    """Helper to extract clean text from either ChatMessage or string response."""
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, list):
            parts = [c.get("text", "") for c in content if isinstance(c, dict) and "text" in c]
            return "".join(parts).strip() if parts else str(content).strip()
        return str(content).strip()
    return str(response).strip()


def run_financial_advisor_demo(llm):
    """Demonstrate a simple single-variable PromptTemplate."""
    print("\n" + "=" * 60)
    print("1. Financial Advisor Prompt Template")
    print("=" * 60)

    demo_template = """I want you to act as an acting financial advisor for people.
In an easy way, explain the basics of {financial_concept}."""

    prompt = PromptTemplate(
        input_variables=['financial_concept'],
        template=demo_template
    )

    formatted = prompt.format(financial_concept='income tax')
    print("\n[Formatted Prompt for 'income tax']:\n" + formatted)

    if llm:
        print("\n[Executing Chain for concept 'GDP']...")
        chain = prompt | llm
        response = chain.invoke({'financial_concept': 'GDP'})
        print("\n[Model Output]:")
        print(extract_output_text(response))


def run_translation_demo(llm):
    """Demonstrate a multi-variable PromptTemplate for language translation."""
    print("\n" + "=" * 60)
    print("2. Language Translation Chain")
    print("=" * 60)

    template = """In an easy way translate the following sentence '{sentence}' into {target_language}"""
    language_prompt = PromptTemplate(
        input_variables=["sentence", 'target_language'],
        template=template,
    )

    formatted = language_prompt.format(sentence="How are you", target_language='hindi')
    print("\n[Formatted Prompt]:\n" + formatted)

    if llm:
        print("\n[Executing Translation Chain]...")
        chain = language_prompt | llm
        result = chain.invoke({"sentence": "Hello How are you", "target_language": "hindi"})
        print("\n[Translation Output]:")
        print(extract_output_text(result))


def run_few_shot_demo(llm):
    """Demonstrate FewShotPromptTemplate for antonym generation."""
    print("\n" + "=" * 60)
    print("3. Few-Shot Prompt Template (Antonyms)")
    print("=" * 60)

    examples = [
        {"word": "happy", "antonym": "sad"},
        {"word": "tall", "antonym": "short"},
    ]

    example_formatter_template = """Word: {word}
Antonym: {antonym}
"""

    example_prompt = PromptTemplate(
        input_variables=["word", "antonym"],
        template=example_formatter_template,
    )

    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="Give the antonym of every input\n",
        suffix="Word: {input}\nAntonym: ",
        input_variables=["input"],
        example_separator="\n",
    )

    formatted = few_shot_prompt.format(input='big')
    print("\n[Formatted Few-Shot Prompt for 'big']:\n" + formatted)

    if llm:
        print("\n[Executing Few-Shot Chain for 'big']...")
        chain = few_shot_prompt | llm
        result = chain.invoke({"input": "big"})
        print("\n[Antonym Output]:")
        print(extract_output_text(result))


def main():
    llm = get_llm()
    run_financial_advisor_demo(llm)
    run_translation_demo(llm)
    run_few_shot_demo(llm)
    print("\n" + "=" * 60)
    print("Execution completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
