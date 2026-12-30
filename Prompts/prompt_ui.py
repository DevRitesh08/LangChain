import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import GroqError
from httpx import TimeoutException
from langchain_core.load import loads
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

st.header('Reasearch Tool')

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template_path = Path(__file__).resolve().with_name("template.json")
# Deprecated API; it will be removed in a future LangChain release.
# template = load_prompt(str(template_path))
template = loads(
    template_path.read_text(encoding="utf-8"),
    allowed_objects=[PromptTemplate],
)



if st.button('Summarize'):
    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY was not found. Add it to the project .env file.")
    else:
        with st.spinner("Generating summary with Groq..."):
            try:
                model = ChatGroq(model="openai/gpt-oss-120b")
                chain = template | model
                result = chain.invoke({
                    'paper_input':paper_input,
                    'style_input':style_input,
                    'length_input':length_input
                })
            except GroqError as error:
                st.error(f"Groq request failed: {error}")
            except TimeoutException:
                st.error("Groq request timed out. Please try again.")
            else:
                st.write(result.content)