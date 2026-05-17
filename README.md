# Chapter 1: LLM Fundamentals

A hands-on Python project exploring how large language models work under the hood — from raw API calls to token economics. Built with Google Gemini 2.5 Flash.

---

## What We Built

Five experiments that progressively reveal how LLMs behave, how they're priced, and how prompt design directly affects cost.

---

## Experiments

### 1. Basic API Call
A single prompt sent to the model with full token usage printed alongside the response.

**What we learned:** Every API call returns `prompt_token_count` and `candidates_token_count`. Tokens are the unit of measurement for everything — speed, cost, and context limits.

---

### 2. Temperature Experiment
The same prompt ("give me a creative name for a productivity app") sent three times at temperatures 0, 0.5, and 1.0.

**What we learned:** Temperature controls the probability distribution over the model's next-token choices. At 0 the output is near-deterministic; at 1.0 it's more varied and creative. The token counts stay roughly the same — temperature affects *what* is said, not *how much*.

---

### 3. Context Window Growth
A three-turn conversation where the full message history is sent back to the model on every turn.

**What we learned:** Input token count grows with every turn because the model has no memory of its own — you pay to re-send the entire conversation each time. By turn 3, you're paying for turns 1 and 2 all over again. This is the core mechanic behind why long conversations get expensive.

---

### 4. Token Cost Calculator
A pure-math function that computes the dollar cost of any input/output token combination using Gemini 2.5 Flash pricing ($0.30/1M input, $2.50/1M output).

**What we learned:** Output tokens cost ~8× more than input tokens. Verbose model responses have a measurable, predictable price. At scale, a few extra sentences per response adds up fast.

---

### 5. Smart Conversation (PM-Style Context Management)
The same three-turn conversation as Experiment 3, but with a system prompt instructing the model to keep every response under 75 words and offer to elaborate on request.

A side-by-side comparison is printed at the end showing total tokens and cost for both approaches.

**What we learned:** A single sentence in a system prompt can dramatically reduce output token counts. When those shorter responses are then fed back as context in subsequent turns, input tokens shrink too — the savings compound across the conversation. This is the practical lever PMs and engineers use to control inference costs in production.

---

## Key Takeaways

- **Raw API calls with token tracking** — every response includes exact usage metadata; nothing is hidden.
- **Temperature effects with real data** — creativity is a dial, not a mystery.
- **Context window growth over conversation turns** — you pay for history on every call; context is not free.
- **PM-style context management with measurable cost impact** — prompt constraints are an engineering tool, not just a UX preference.

---

## Setup

```bash
# Install dependencies
pip install google-genai python-dotenv

# Add your API key
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here

# Run all experiments
python explore.py
```

---

## Project Structure

```
chapter1-llm-fundamentals/
├── explore.py   # All five experiments
├── .env         # API key (not committed — see .gitignore)
└── README.md
```
