# Physics Study Buddy

A Retrieval-Augmented Generation (RAG) assistant designed to help B.Tech Physics students understand course concepts at any hour. The system explains topics faithfully from the syllabus knowledge base without hallucinating formulas, using an agentic workflow built with LangGraph.

## Core Functionality

The assistant uses a multi-node graph to process student queries:

*   **Intelligent Routing**: Automatically determines if a query requires knowledge base retrieval, the syllabus tool, or a response from conversation history.
*   **Contextual Retrieval**: Utilizes a local NumPy-based vector store to find relevant physics concepts, formulas, and laws from the course syllabus.
*   **Syllabus Tool**: Returns a structured list of all covered topics and targeted exam study tips.
*   **Faithfulness Evaluation**: Includes a self-correction loop that scores responses on how strictly they adhere to the retrieved context, preventing formula hallucination.

## Tech Stack

*   **LLM**: Llama 3.3 70B (via Groq)
*   **Frameworks**: LangGraph, LangChain
*   **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
*   **Frontend**: Streamlit
*   **Database**: In-memory NumPy vector collection

## Topics Covered (Knowledge Base)

1.  Newton's Laws of Motion
2.  Work, Energy and Power
3.  Rotational Motion and Moment of Inertia
4.  Gravitation
5.  Oscillations and Simple Harmonic Motion
6.  Waves and Sound
7.  Thermodynamics
8.  Electrostatics
9.  Current Electricity and Circuits
10. Electromagnetic Induction and Faraday's Law
11. Optics — Reflection and Refraction
12. Modern Physics — Photoelectric Effect and Bohr Model

## Project Structure

*   `agent.py`: The core agentic logic and LangGraph definition.
*   `capstone_streamlit.py`: The Streamlit web interface and session management.
*   `day13_capstone.ipynb`: Development notebook for testing components and logic.
*   `.env`: Environment configuration for API keys.

## Setup Instructions

### Prerequisites

*   Python 3.10+
*   Groq API Key

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Laxmi1833/Capstone-STUDY_BUDDY_PHYSICS.git
   cd Physics_Study_Buddy
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:
   Create a `.env` file in the root directory and add your Groq API key:
   ```text
   GROQ_API_KEY=your_api_key_here
   ```

### Running the Application

To start the Streamlit interface:
```bash
streamlit run capstone_streamlit.py
```

## How it Works

The system implements a state machine where the student's question passes through a series of nodes:

1. **Memory**: Prepares conversation history (up to last 6 messages for context).
2. **Router**: Decides the next step — `retrieve` (concept lookup), `tool` (syllabus overview), or `memory_only` (conversational follow-up).
3. **Retrieval**: Fetches the top-3 most relevant physics topic chunks using cosine similarity.
4. **Tool**: Returns the full syllabus topic list and targeted exam tips.
5. **Answer**: Synthesizes a response strictly from the retrieved context; the system prompt explicitly forbids inventing or modifying formulas.
6. **Evaluation**: Checks the answer for faithfulness (0.0–1.0). If the score is below 0.7, it triggers a retry to correct any hallucinated content.

## Example Questions

*   *Explain Newton's Second Law with the formula.*
*   *What is the escape velocity formula?*
*   *How does Faraday's Law of Induction work?*
*   *What is the Bohr model energy level formula?*
*   *What topics are covered in the syllabus?*
*   *Give me exam study tips.*
