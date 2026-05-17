import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"


def basic_call():
    prompt = "Explain what a large language model is in 2-3 sentences."
    response = client.models.generate_content(model=MODEL, contents=prompt)

    print(f"Prompt: {prompt}\n")
    print(f"Response:\n{response.text}")
    print(f"\nToken usage:")
    print(f"  Input tokens:  {response.usage_metadata.prompt_token_count}")
    print(f"  Output tokens: {response.usage_metadata.candidates_token_count}")


def temperature_experiment():
    prompt = "Give me a creative name for a productivity app"
    temperatures = [0, 0.5, 1.0]
    results = []

    for temp in temperatures:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temp),
        )
        results.append({
            "temperature": temp,
            "text": response.text.strip().replace("\n", " "),
            "input_tokens": response.usage_metadata.prompt_token_count,
            "output_tokens": response.usage_metadata.candidates_token_count,
        })

    print(f"Prompt: '{prompt}'\n")
    print(f"{'Temp':<8} {'In tok':<9} {'Out tok':<9} Response")
    print("-" * 78)
    for r in results:
        print(f"{r['temperature']:<8} {r['input_tokens']:<9} {r['output_tokens']:<9} {r['text']}")


def context_window_demo():
    turns = [
        "My name is Alex and I'm learning about AI.",
        "What field of AI should I focus on first?",
        "How long will it take to become proficient?",
    ]

    history = []
    total_input = 0
    total_output = 0

    for i, user_message in enumerate(turns, 1):
        history.append(types.Content(role="user", parts=[types.Part(text=user_message)]))

        response = client.models.generate_content(model=MODEL, contents=history)
        assistant_text = response.text
        history.append(types.Content(role="model", parts=[types.Part(text=assistant_text)]))

        in_tok = response.usage_metadata.prompt_token_count
        out_tok = response.usage_metadata.candidates_token_count
        total_input += in_tok
        total_output += out_tok

        preview = assistant_text.strip().replace("\n", " ")[:110]
        ellipsis = "..." if len(assistant_text.strip()) > 110 else ""

        print(f"Turn {i}  |  input: {in_tok:>4} tokens  output: {out_tok:>3} tokens  |  window total: {in_tok + out_tok}")
        print(f"  User: {user_message}")
        print(f"  AI:   {preview}{ellipsis}")
        print()

    return total_input, total_output


def token_cost_calculator(input_tokens: int, output_tokens: int):
    INPUT_RATE = 0.30   # $ per 1M tokens
    OUTPUT_RATE = 2.50  # $ per 1M tokens

    input_cost = (input_tokens / 1_000_000) * INPUT_RATE
    output_cost = (output_tokens / 1_000_000) * OUTPUT_RATE
    total_cost = input_cost + output_cost

    print(f"  Model:         gemini-2.5-flash")
    print(f"  Input rate:    ${INPUT_RATE:.2f} / 1M tokens")
    print(f"  Output rate:   ${OUTPUT_RATE:.2f} / 1M tokens")
    print()
    print(f"  Input tokens:  {input_tokens:>10,}")
    print(f"  Output tokens: {output_tokens:>10,}")
    print()
    print(f"  Input cost:    ${input_cost:.6f}")
    print(f"  Output cost:   ${output_cost:.6f}")
    print(f"  {'─' * 30}")
    print(f"  Total cost:    ${total_cost:.6f}")
    print()
    print(f"  For $1.00 you get:")
    print(f"    {int(1_000_000 / INPUT_RATE):>12,}  input tokens")
    print(f"    {int(1_000_000 / OUTPUT_RATE):>12,}  output tokens")


def smart_conversation(baseline_input: int, baseline_output: int):
    turns = [
        "My name is Alex and I'm learning about AI.",
        "What field of AI should I focus on first?",
        "How long will it take to become proficient?",
    ]

    system_prompt = (
        "You are a concise AI assistant. Keep every response under 75 words. "
        "At the end of each response, offer to elaborate if the user wants more detail."
    )

    history = []
    total_input = 0
    total_output = 0

    for i, user_message in enumerate(turns, 1):
        history.append(types.Content(role="user", parts=[types.Part(text=user_message)]))

        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        assistant_text = response.text
        history.append(types.Content(role="model", parts=[types.Part(text=assistant_text)]))

        in_tok = response.usage_metadata.prompt_token_count
        out_tok = response.usage_metadata.candidates_token_count
        total_input += in_tok
        total_output += out_tok

        preview = assistant_text.strip().replace("\n", " ")[:110]
        ellipsis = "..." if len(assistant_text.strip()) > 110 else ""

        print(f"Turn {i}  |  input: {in_tok:>4} tokens  output: {out_tok:>3} tokens  |  window total: {in_tok + out_tok}")
        print(f"  User: {user_message}")
        print(f"  AI:   {preview}{ellipsis}")
        print()

    INPUT_RATE = 0.30
    OUTPUT_RATE = 2.50
    baseline_cost = (baseline_input / 1_000_000) * INPUT_RATE + (baseline_output / 1_000_000) * OUTPUT_RATE
    smart_cost = (total_input / 1_000_000) * INPUT_RATE + (total_output / 1_000_000) * OUTPUT_RATE

    print(f"  {'':25} {'context_window_demo':>20} {'smart_conversation':>20}")
    print(f"  {'-' * 65}")
    print(f"  {'Total input tokens':25} {baseline_input:>20,} {total_input:>20,}")
    print(f"  {'Total output tokens':25} {baseline_output:>20,} {total_output:>20,}")
    print(f"  {'Total tokens':25} {baseline_input + baseline_output:>20,} {total_input + total_output:>20,}")
    print(f"  {'Cost':25} ${baseline_cost:>19.6f} ${smart_cost:>19.6f}")
    print(f"  {'Savings':25} ${baseline_cost - smart_cost:>19.6f}")


def _header(title: str):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print()


def main():
    _header("EXPERIMENT 1: Basic API Call")
    basic_call()

    _header("EXPERIMENT 2: Temperature Experiment")
    temperature_experiment()

    _header("EXPERIMENT 3: Context Window Growth")
    baseline_input, baseline_output = context_window_demo()

    _header("EXPERIMENT 4: Token Cost Calculator")
    token_cost_calculator(input_tokens=50_000, output_tokens=10_000)

    _header("EXPERIMENT 5: Smart Conversation (PM-style context management)")
    smart_conversation(baseline_input, baseline_output)


if __name__ == "__main__":
    main()
