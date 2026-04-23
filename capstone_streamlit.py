# ============================================================
# capstone_streamlit.py — Physics Study Buddy
# Run: streamlit run capstone_streamlit.py
# ============================================================

import streamlit as st
import uuid
import os
from dotenv import load_dotenv
from typing import TypedDict, List

from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import numpy as np

class NumpyCollection:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.metadatas = []
        self.ids = []

    def add(self, documents, embeddings, ids, metadatas):
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)
        self.ids.extend(ids)
        self.metadatas.extend(metadatas)
        self.np_embeddings = np.array(self.embeddings, dtype=np.float32)
        norms = np.linalg.norm(self.np_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.np_embeddings = self.np_embeddings / norms

    def query(self, query_embeddings, n_results=3):
        q_emb = np.array(query_embeddings, dtype=np.float32)
        q_norms = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_norms[q_norms == 0] = 1e-10
        q_emb = q_emb / q_norms
        similarities = np.dot(q_emb, self.np_embeddings.T)
        out_docs = []
        out_meta = []
        for i in range(len(similarities)):
            sim = similarities[i]
            top_indices = np.argsort(sim)[::-1][:n_results]
            out_docs.append([self.documents[idx] for idx in top_indices])
            out_meta.append([self.metadatas[idx] for idx in top_indices])
        return {"documents": out_docs, "metadatas": out_meta}

    def count(self):
        return len(self.documents)

load_dotenv()

st.set_page_config(
    page_title="Physics Study Buddy", page_icon="⚛️", layout="centered"
)
st.title("⚛️ Physics Study Buddy")
st.caption("Your AI tutor for B.Tech Physics — concept help, formulas, and explanations 24/7.")

# ============================================================
# KNOWLEDGE BASE — B.Tech Physics Syllabus
# ============================================================
DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Newton's Laws of Motion",
        "text": (
            "Newton's First Law (Law of Inertia): A body remains at rest or in uniform "
            "motion in a straight line unless acted upon by a net external force. "
            "Newton's Second Law: The net force on a body equals its mass times acceleration: F = ma. "
            "Newton's Third Law: For every action there is an equal and opposite reaction. "
            "These laws form the foundation of classical mechanics and apply to macroscopic "
            "objects moving at speeds much less than the speed of light."
        ),
    },
    {
        "id": "doc_002",
        "topic": "Work, Energy and Power",
        "text": (
            "Work is defined as W = F · d · cos(θ), where θ is the angle between force and displacement. "
            "The work-energy theorem states that the net work done on an object equals its change in "
            "kinetic energy: W_net = ΔKE = (1/2)mv² − (1/2)mu². "
            "Potential energy stored in a spring is PE = (1/2)kx², where k is the spring constant. "
            "Power is the rate of doing work: P = W/t = F·v. "
            "The law of conservation of energy states that energy can neither be created nor destroyed, "
            "only converted from one form to another."
        ),
    },
    {
        "id": "doc_003",
        "topic": "Rotational Motion and Moment of Inertia",
        "text": (
            "Rotational kinematics mirrors linear kinematics: angular velocity ω = dθ/dt, "
            "angular acceleration α = dω/dt. "
            "The rotational analogue of Newton's second law is τ = Iα, where τ is torque and "
            "I is the moment of inertia. "
            "For a point mass: I = mr². For a solid cylinder about its axis: I = (1/2)MR². "
            "For a thin rod about its centre: I = (1/12)ML². "
            "The parallel-axis theorem states: I = I_cm + Md², where d is the distance from the "
            "centre of mass to the new axis. Angular momentum L = Iω is conserved when net torque is zero."
        ),
    },
    {
        "id": "doc_004",
        "topic": "Gravitation",
        "text": (
            "Newton's Law of Universal Gravitation: F = G·m₁·m₂/r², where G = 6.674 × 10⁻¹¹ N·m²/kg². "
            "Acceleration due to gravity at Earth's surface: g = GM_E/R_E² ≈ 9.8 m/s². "
            "Gravitational potential energy: U = −GMm/r. "
            "Escape velocity from Earth's surface: v_e = √(2gR_E) ≈ 11.2 km/s. "
            "Orbital velocity for a satellite: v_o = √(GM_E/r). "
            "Kepler's Third Law: T² ∝ r³, where T is the orbital period and r is the semi-major axis."
        ),
    },
    {
        "id": "doc_005",
        "topic": "Oscillations and Simple Harmonic Motion",
        "text": (
            "Simple Harmonic Motion (SHM) occurs when the restoring force is proportional to displacement: "
            "F = −kx. The equation of motion is x(t) = A·cos(ωt + φ), where A is amplitude, "
            "ω = √(k/m) is angular frequency, and φ is initial phase. "
            "Period of a simple pendulum: T = 2π√(L/g), valid for small angles. "
            "Period of a spring-mass system: T = 2π√(m/k). "
            "Total energy in SHM is constant: E = (1/2)kA² = (1/2)mω²A²."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Waves and Sound",
        "text": (
            "A transverse wave has particle displacement perpendicular to wave propagation; "
            "a longitudinal wave has displacement parallel to propagation. "
            "Wave speed: v = fλ, where f is frequency and λ is wavelength. "
            "The general wave equation: y(x,t) = A·sin(kx − ωt), where k = 2π/λ is wave number. "
            "Speed of sound in air at 0°C ≈ 331 m/s; it increases by about 0.6 m/s per °C. "
            "The Doppler effect formula (source moving toward observer): f' = f·(v + v_o)/(v − v_s). "
            "Standing waves on a string fixed at both ends: λ_n = 2L/n, f_n = nv/2L."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Thermodynamics",
        "text": (
            "Zeroth Law: If two systems are each in thermal equilibrium with a third, they are in "
            "thermal equilibrium with each other. "
            "First Law: ΔU = Q − W, where ΔU is change in internal energy, Q is heat added, W is work done by the system. "
            "Second Law: Heat cannot spontaneously flow from a cold body to a hot body. Entropy of an isolated "
            "system never decreases. "
            "For an ideal gas: PV = nRT, where R = 8.314 J/(mol·K). "
            "Efficiency of a Carnot engine: η = 1 − T_C/T_H, where T_C and T_H are cold and hot reservoir temperatures in Kelvin."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Electrostatics",
        "text": (
            "Coulomb's Law: F = k_e·q₁·q₂/r², where k_e = 9 × 10⁹ N·m²/C² (= 1/4πε₀). "
            "Electric field due to a point charge: E = k_e·q/r², direction away from positive charge. "
            "Electric potential: V = k_e·q/r; relation to field: E = −dV/dr. "
            "Gauss's Law: The total electric flux through a closed surface equals the enclosed charge divided "
            "by ε₀: ∮E·dA = Q_enc/ε₀. "
            "Capacitance of a parallel plate capacitor: C = ε₀·A/d. "
            "Energy stored in a capacitor: U = (1/2)CV² = Q²/(2C)."
        ),
    },
    {
        "id": "doc_009",
        "topic": "Current Electricity and Circuits",
        "text": (
            "Ohm's Law: V = IR, where V is voltage, I is current, R is resistance. "
            "Resistivity: R = ρL/A, where ρ is the resistivity of the material. "
            "Resistors in series: R_total = R₁ + R₂ + … Resistors in parallel: 1/R_total = 1/R₁ + 1/R₂ + … "
            "Kirchhoff's Current Law (KCL): The sum of currents entering a node equals the sum leaving. "
            "Kirchhoff's Voltage Law (KVL): The algebraic sum of voltages around any closed loop is zero. "
            "Power dissipated in a resistor: P = I²R = V²/R = IV."
        ),
    },
    {
        "id": "doc_010",
        "topic": "Electromagnetic Induction and Faraday's Law",
        "text": (
            "Faraday's Law of Induction: The induced EMF in a coil is equal to the negative rate of change "
            "of magnetic flux: ε = −dΦ_B/dt, where Φ_B = B·A·cos(θ). "
            "Lenz's Law: The induced current opposes the change in flux that caused it. "
            "Self-inductance: ε = −L·dI/dt; inductance of a solenoid: L = μ₀·n²·V. "
            "Mutual inductance: ε₂ = −M·dI₁/dt. "
            "Energy stored in an inductor: U = (1/2)LI²."
        ),
    },
    {
        "id": "doc_011",
        "topic": "Optics — Reflection and Refraction",
        "text": (
            "Law of Reflection: angle of incidence = angle of reflection (both measured from the normal). "
            "Snell's Law of Refraction: n₁·sin(θ₁) = n₂·sin(θ₂). "
            "Mirror formula: 1/v + 1/u = 1/f, where f = R/2 for a spherical mirror. "
            "Lens formula: 1/v − 1/u = 1/f; magnification m = −v/u. "
            "Total internal reflection occurs when θ ≥ θ_c where sin(θ_c) = n₂/n₁ (n₁ > n₂). "
            "For a convex lens, f > 0; for a concave lens, f < 0."
        ),
    },
    {
        "id": "doc_012",
        "topic": "Modern Physics — Photoelectric Effect and Bohr Model",
        "text": (
            "Planck's quantum hypothesis: E = hf, where h = 6.626 × 10⁻³⁴ J·s. "
            "Photoelectric effect: maximum kinetic energy of emitted electrons KE_max = hf − φ, "
            "where φ is the work function of the metal. "
            "de Broglie wavelength: λ = h/p = h/(mv). "
            "Bohr model of hydrogen atom: electron orbits have quantised angular momentum L = nℏ. "
            "Energy of nth level: E_n = −13.6/n² eV. "
            "Heisenberg Uncertainty Principle: Δx·Δp ≥ ℏ/2."
        ),
    },
]

FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES = 2


# ============================================================
# LOAD AGENT (cached — only runs once per session)
# ============================================================
@st.cache_resource
def load_agent():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    collection = NumpyCollection()
    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
    )

    # ── Node definitions ───────────────────────────────────
    class CapstoneState(TypedDict):
        question: str
        messages: List[dict]
        route: str
        retrieved: str
        sources: List[str]
        tool_result: str
        answer: str
        faithfulness: float
        eval_retries: int

    def memory_node(state):
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        return {"messages": msgs}

    def router_node(state):
        question = state["question"]
        messages = state.get("messages", [])
        recent = (
            "; ".join(f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1])
            or "none"
        )
        prompt = f"""You are a router for a Physics Study Buddy assistant for B.Tech students.
Available routes:
- retrieve: search the physics knowledge base (concepts, formulas, laws from the syllabus)
- memory_only: answer from conversation history (e.g. 'what did you just say?' or 'can you repeat that?')
- tool: look up syllabus overview, unit list, or suggest exam tips (questions like 'what topics are covered?', 'what units should I study?')

Recent conversation: {recent}
Current question: {question}
Reply with ONLY one word: retrieve / memory_only / tool"""
        decision = llm.invoke(prompt).content.strip().lower()
        if "memory" in decision:
            decision = "memory_only"
        elif "tool" in decision:
            decision = "tool"
        else:
            decision = "retrieve"
        return {"route": decision}

    def retrieval_node(state):
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(
            f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks))
        )
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state):
        return {"retrieved": "", "sources": []}

    def tool_node(state):
        units = [d["topic"] for d in DOCUMENTS]
        lines = ["📘 B.Tech Physics Syllabus — Topics Covered:"]
        for i, unit in enumerate(units, 1):
            lines.append(f"  {i:02d}. {unit}")
        lines.append("")
        lines.append("📝 Exam Tips:")
        lines.append("  • Understand derivations — examiners often ask for proof of formulas.")
        lines.append("  • Memorise SI units for every physical quantity.")
        lines.append("  • Practice numerical problems after understanding each concept.")
        lines.append("  • Focus on Modern Physics and Thermodynamics — high-weightage units.")
        lines.append("  • Draw clear free-body or ray diagrams wherever applicable.")
        return {"tool_result": "\n".join(lines)}

    def answer_node(state):
        question = state["question"]
        retrieved = state.get("retrieved", "")
        tool_result = state.get("tool_result", "")
        messages = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        context_parts = []
        if retrieved:
            context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:
            context_parts.append(f"SYLLABUS & STUDY TIPS:\n{tool_result}")
        context = "\n\n".join(context_parts)
        if context:
            system_content = f"""You are a Physics Study Buddy for B.Tech students.
Your role is to clearly explain physics concepts from the course syllabus.
Answer using ONLY the information provided in the context below.
If a formula appears in the context, reproduce it exactly — do NOT invent or modify formulas.
If the answer is not in the context, say: This topic is not covered in my current knowledge base. Please refer to your course textbook.
Do NOT add information from your training data beyond what the context states.

{context}"""
        else:
            system_content = (
                "You are a Physics Study Buddy for B.Tech students. "
                "Answer based on the conversation history."
            )
        if eval_retries > 0:
            system_content += (
                "\n\nIMPORTANT: Answer using ONLY information explicitly stated in the context above. "
                "Do not invent formulas."
            )
        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(
                HumanMessage(content=msg["content"])
                if msg["role"] == "user"
                else AIMessage(content=msg["content"])
            )
        lc_msgs.append(HumanMessage(content=question))
        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    def eval_node(state):
        answer = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)
        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}
        prompt = f"""Rate faithfulness: does this answer use ONLY information from the context?
Reply with ONLY a number between 0.0 and 1.0.
Context: {context}
Answer: {answer[:300]}"""
        result = llm.invoke(prompt).content.strip()
        try:
            score = float(result.split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except:
            score = 0.5
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state):
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    def route_decision(state):
        route = state.get("route", "retrieve")
        if route == "tool":
            return "tool"
        if route == "memory_only":
            return "skip"
        return "retrieve"

    def eval_decision(state):
        score = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # ── Assemble graph ─────────────────────────────────────
    g = StateGraph(CapstoneState)
    g.add_node("memory", memory_node)
    g.add_node("router", router_node)
    g.add_node("retrieve", retrieval_node)
    g.add_node("skip", skip_retrieval_node)
    g.add_node("tool", tool_node)
    g.add_node("answer", answer_node)
    g.add_node("eval", eval_node)
    g.add_node("save", save_node)
    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges(
        "router",
        route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"},
    )
    g.add_edge("retrieve", "answer")
    g.add_edge("skip", "answer")
    g.add_edge("tool", "answer")
    g.add_edge("answer", "eval")
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    g.add_edge("save", END)

    agent_app = g.compile(checkpointer=MemorySaver())
    return agent_app, embedder, collection


# ── Load everything ────────────────────────────────────────
try:
    agent_app, embedder, collection = load_agent()
    st.success(f"✅ Physics knowledge base loaded — {collection.count()} topics ready")
except Exception as e:
    st.error(f"Failed to load agent: {e}")
    st.stop()

# ============================================================
# SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]
if "last_meta" not in st.session_state:
    st.session_state.last_meta = {}

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚛️ About")
    st.write(
        "AI-powered Physics Study Buddy for B.Tech students. "
        "Ask me anything about your physics syllabus — concepts, formulas, derivations, and exam tips."
    )
    st.divider()

    st.subheader("📚 Topics Covered")
    for d in DOCUMENTS:
        st.write(f"• {d['topic']}")
    st.divider()

    st.subheader("💡 Try asking...")
    st.write("• *Explain Newton's Second Law*")
    st.write("• *What is the formula for escape velocity?*")
    st.write("• *How does Faraday's Law work?*")
    st.write("• *What topics should I focus on for exams?*")
    st.divider()

    st.subheader("🔖 Session")
    st.code(f"Thread: {st.session_state.thread_id}")

    if st.session_state.last_meta:
        st.subheader("Last Response Info")
        st.write(f"**Route:** {st.session_state.last_meta.get('route', '—')}")
        faith = st.session_state.last_meta.get("faithfulness", 0)
        color = "🟢" if faith >= 0.7 else "🟡"
        st.write(f"**Faithfulness:** {color} {faith:.2f}")
        sources = st.session_state.last_meta.get("sources", [])
        if sources:
            st.write("**Sources:**")
            for s in sources:
                st.write(f"  • {s}")
    st.divider()

    if st.button("🗑️ New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.last_meta = {}
        st.rerun()

# ============================================================
# CHAT UI
# ============================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Ask about a physics concept, formula, or topic..."):
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Searching the physics knowledge base..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer = result.get("answer", "Sorry, I could not generate an answer.")

        st.write(answer)

        faith = result.get("faithfulness", 0.0)
        sources = result.get("sources", [])
        route = result.get("route", "")

        if sources:
            st.caption(f"📎 Sources: {' · '.join(sources)}")
        if faith > 0:
            color = "🟢" if faith >= 0.7 else "🟡"
            st.caption(f"{color} Faithfulness: {faith:.2f}  |  Route: {route}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.last_meta = {
        "route": route,
        "faithfulness": faith,
        "sources": sources,
    }
