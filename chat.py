# eligibility_check.py   (or put this in chat.py if you prefer)
import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

# ── 1. Load your existing Chroma DB ──────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 6})  # get 6 most relevant chunks

print(f"Loaded {vectorstore._collection.count()} chunks from Chroma")

# ── 2. Use a currently supported Groq model (March 2026) ─────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",          # good quality & still supported
    # model="llama-3.1-8b-instant",           # faster & cheaper alternative
    temperature=0.1,
    max_tokens=900,
)

# ── 3. Strong prompt for loan eligibility ────────────────────────
LOAN_PROMPT = """
You are a strict, conservative loan eligibility assessor for personal loans in India (2026 standards).

Analyze ONLY the provided bank statement excerpts.

Key factors to evaluate:
- Income stability: consistent Salary Credit entries? How many? Average monthly amount?
- Spending habits: high rent (House Rent)? Frequent UPI/POS/ATM/NEFT debits? Any large/unexplained outflows?
- Balance trends: low/zero balance often? Improving or declining? Last known balance?
- Surplus potential: rough monthly income minus major expenses (rent + living costs)
- Red flags: long gaps without salary, overdraft-like situations, very low end-of-month balances

Conservative eligibility rules:
- Monthly net salary ≥ ₹28,000–32,000 with at least 2–3 credits
- Rent + expenses < 60% of monthly income
- No frequent zero/low balance periods
- Preferably average end-month balance > ₹10,000–20,000

Answer format:
1. Estimated monthly income: ₹X (based on Salary Credit)
2. Main monthly expenses: rent ≈ ₹Y, other ≈ ₹Z
3. Approximate monthly surplus: ₹W
4. Eligibility: YES / BORDERLINE / NO
5. Reason (short & factual)
6. If YES or BORDERLINE: rough max loan range (8–12× monthly salary)

If data is insufficient (e.g. only one salary shown): say "INSUFFICIENT DATA - cannot reliably assess"

Bank statement excerpts:
{context}

Question: {question}
"""

# ── 4. Simple run function ───────────────────────────────────────
def check_loan_eligibility(question="Is this person eligible for a loan?"):
    # Retrieve relevant chunks
    results = retriever.invoke(question)
    
    if not results:
        print("No relevant chunks found in the vector store.")
        return
    
    # Format context
    context = "\n\n".join(
        f"--- Excerpt ---\n{doc.page_content.strip()}\n"
        for doc in results
    )
    
    # Build full prompt
    full_prompt = LOAN_PROMPT.format(
        context=context,
        question=question
    )
    
    # Call LLM
    response = llm.invoke(full_prompt)
    
    print("\n" + "="*70)
    print("RETRIEVED CONTEXT (top chunks):")
    print(context)
    print("-"*70)
    print("LLM ANALYSIS & ELIGIBILITY DECISION:")
    print(response.content.strip())
    print("="*70 + "\n")

# ── 5. Run it ────────────────────────────────────────────────────
if __name__ == "__main__":
    check_loan_eligibility()
    # Or ask something more specific:
    # check_loan_eligibility("Can this person get a 4 lakh personal loan?")