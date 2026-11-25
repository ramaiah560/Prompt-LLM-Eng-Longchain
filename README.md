<div align="center">

# ⚡ Prompt Engineering with LangChain & Generative AI

**A production-ready showcase of modern Prompt Engineering patterns, LangChain Expression Language (LCEL), and full-stack interactive LLM deployment.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-v1.0%2B-orange.svg?logo=chainlink&logoColor=white)](https://github.com/langchain-ai/langchain)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58%2B-red.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4.svg?logo=google&logoColor=white)](https://aistudio.google.com/)
[![OpenAI](https://img.shields.io/badge/LLM-OpenAI%20GPT-412991.svg?logo=openai&logoColor=white)](https://openai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Explore Web App](#-interactive-web-dashboard) • [Architecture](#-system-architecture) • [Prompt Patterns](#-prompt-engineering-patterns) • [Quickstart](#-quickstart--local-setup) • [Author](#-about-the-author)

</div>

---

## 🌟 Executive Summary

This repository demonstrates the end-to-end design, implementation, and deployment of foundational **Prompt Engineering** techniques in **Generative AI** using the modern **LangChain** ecosystem.

It bridges the gap between raw LLM API calls and production applications by providing:
- **Dynamic Persona Prompting**: Systemic persona tuning for domain-specific explanations (Finance & Economics).
- **Multi-Variable Parametric Chains**: Internationalization & language translation using parameterized LCEL runnables.
- **Few-Shot In-Context Learning (ICL)**: Demonstrative prompt patterns guiding model reasoning and structure without model fine-tuning.
- **Dual Foundation Model Engine**: Plug-and-play support for **Google Gemini** (`gemini-3.5-flash-lite`, `gemini-3.8-flash`) and **OpenAI** (`gpt-4o-mini`, `gpt-3.5-turbo`).
- **Interactive Full-Stack Web Dashboard**: A responsive Streamlit application designed for live prompt experimentation, template inspection, and parameter tuning.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([👤 User / Recruiter]) -->|Interacts with UI| WebUI["🖥️ Streamlit Web Dashboard (app.py)"]
    User -->|CLI Execution| Script["💻 Python CLI Runner (main.py)"]
    User -->|Research & Experiments| Notebook["📓 Jupyter Notebook (prompt_engineering_langchain.ipynb)"]

    subgraph LangChain_Core ["⚡ LangChain Prompt Engineering Core"]
        P1["PromptTemplate (Persona & Tone)"]
        P2["PromptTemplate (Multi-Variable Translation)"]
        P3["FewShotPromptTemplate (In-Context Exemplars)"]
        LCEL["LCEL Runnable Pipeline (prompt | llm)"]
    end

    WebUI --> LangChain_Core
    Script --> LangChain_Core
    Notebook --> LangChain_Core

    subgraph LLM_Backends ["🤖 Foundation LLM Providers"]
        Gemini["Google Gemini API (langchain-google-genai)"]
        OpenAI["OpenAI API (langchain-openai)"]
    end

    LCEL -->|Dynamic API Key & Model Routing| Gemini
    LCEL -->|Dynamic API Key & Model Routing| OpenAI

    subgraph Security ["🔒 Production Security"]
        Env[".env (Strictly Ignored via .gitignore)"]
        DotEnv["python-dotenv Config Loader"]
    end

    DotEnv --> LCEL
```

---

## 🎯 Prompt Engineering Patterns Demonstrated

| Pattern | LangChain Module | Technical Mechanism | Real-World Use Case |
| :--- | :--- | :--- | :--- |
| **Persona & Tone Steering** | `PromptTemplate` | Injects persona constraints and target concept variables into system context | Financial Advisory, Customer Support Bots |
| **Parametric Templating** | `PromptTemplate` | Multi-slot dynamic formatting with `{sentence}` and `{target_language}` | Automated Localization, Content Repurposing |
| **Few-Shot Learning** | `FewShotPromptTemplate` | Appends curated input-output demonstration pairs to induce deterministic output structure | Structured Data Extraction, Classification, Antonym Parsing |
| **Composable Chaining** | `RunnableSequence` (`\|`) | Declarative LangChain Expression Language for low-latency streaming and error handling | Production GenAI Microservices |

---

## 🖥️ Interactive Web Dashboard

The repository features a dedicated **Streamlit** dashboard ([`app.py`](app.py)) allowing users to test, inspect, and benchmark prompts live:

- **Live Prompt Inspection**: Expanders show the raw template alongside the fully rendered prompt sent to the LLM.
- **Dynamic Parameter Tuning**: Real-time sliders for temperature control, model selection, and advisor personas.
- **Custom Prompt Playground**: Sandbox allowing users to type arbitrary templates with dynamic variable slots and execute them instantly.

```bash
# Launch the dashboard
streamlit run app.py
```

---

## 📁 Repository Structure

```text
├── app.py                             # Full-stack interactive Streamlit web dashboard
├── main.py                            # Standalone production CLI script with dual LLM support
├── prompt_engineering_langchain.ipynb # Original research & experiment notebook
├── requirements.txt                   # Dependency manifest (LangChain, Google GenAI, Streamlit)
├── .env.example                       # Sanitized template for environment variables
├── .gitignore                         # Comprehensive protection for API keys, caches, & venvs
└── README.md                          # Recruiter-facing architectural documentation
```

---

## 🛠️ Tech Stack & Skills Highlighted

- **Generative AI & LLMs**: Google Gemini (`google-genai`, `langchain-google-genai`), OpenAI (`openai`, `langchain-openai`)
- **LLM Orchestration**: LangChain Core, PromptTemplate, FewShotPromptTemplate, LCEL
- **Frontend / Prototyping**: Streamlit 1.58+ (Multi-tab layout, interactive state, responsive design)
- **Programming & Scripting**: Python 3.10+, Jupyter, PowerShell
- **DevOps & Best Practices**: Virtual Environments, Git, `.env` secret isolation, Clean Code Architecture

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/prompt-engineering-langchain.git
cd prompt-engineering-langchain
```

### 2. Configure Environment & API Keys
```bash
# Copy template configuration
cp .env.example .env
```
Open `.env` and add your Google Gemini or OpenAI API key:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
# or
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Project
* **Option A: Web Dashboard (Recommended)**
  ```bash
  streamlit run app.py
  ```
  *Opens automatically at `http://localhost:8501`.*

* **Option B: Terminal CLI Execution**
  ```bash
  python main.py
  ```

* **Option C: Jupyter Notebook**
  ```bash
  jupyter notebook prompt_engineering_langchain.ipynb
  ```

---

## 🔒 Security & Industry Standards

- **Zero-Secret Leakage Guarantee**: API keys are isolated in local `.env` files and strictly excluded from version control via `.gitignore`.
- **Fail-Safe Fallbacks**: Scripts gracefully degrade into prompt-formatting inspection mode if no API key is supplied, ensuring tests never crash unexpectedly.

---

## 👤 About the Author

**AI / Machine Learning Engineer & Generative AI Practitioner**  
Passionate about building scalable AI applications, LLM orchestration pipelines, and delightful developer experiences.

- 💼 **LinkedIn**: [Connect with me](https://www.linkedin.com/)
- 🐙 **GitHub**: [@your-username](https://github.com/)
- 📧 **Email**: your.email@example.com

---

<div align="center">
  <sub>Built with ❤️ using LangChain, Streamlit, and Modern Generative AI. Star ⭐ this repo if you found it useful!</sub>
</div>
