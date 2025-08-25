from decouple import config
from dotenv import load_dotenv
load_dotenv()
import os
import asyncio
from agents import Agent, Runner, handoff, RunContextWrapper,set_tracing_disabled
set_tracing_disabled(True)  # Disable tracing for simplicity
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel

# 1. Gemini Client Setup
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
client = AsyncOpenAI(base_url=BASE_URL, api_key=os.getenv("GEMINI_API_KEY"))

model = OpenAIChatCompletionsModel(model="gemini-2.0-flash", openai_client=client)

# 2. Define Sub-Agents
balance_agent = Agent(
    name="Balance Agent",
    instructions="You retrieve and report the user's bank account balance.",
    model=model,
)

transaction_agent = Agent(
    name="Transaction Agent",
    instructions="You fetch recent transactions for the user.",
    model=model,
)

loan_agent = Agent(
    name="Loan Agent",
    instructions="You provide information about user's loans, eligibility, or EMI.",
    model=model,
)

# 3. Handoff Callbacks with RunContextWrapper
async def on_handoff_balance(ctx: RunContextWrapper):
    print("[DEBUG] Handoff → Balance Agent")
    return balance_agent

async def on_handoff_transaction(ctx: RunContextWrapper):
    print("[DEBUG] Handoff → Transaction Agent")
    return transaction_agent

async def on_handoff_loan(ctx: RunContextWrapper):
    print("[DEBUG] Handoff → Loan Agent")
    return loan_agent

# 4. Define Handoffs
handoff_balance = handoff(
    agent=balance_agent,
    on_handoff=on_handoff_balance,
    tool_name_override="get_balance",
    tool_description_override="Retrieve user's account balance",
)

handoff_transaction = handoff(
    agent=transaction_agent,
    on_handoff=on_handoff_transaction,
    tool_name_override="get_transactions",
    tool_description_override="Retrieve user's recent transactions",
)

handoff_loan = handoff(
    agent=loan_agent,
    on_handoff=on_handoff_loan,
    tool_name_override="get_loan_info",
    tool_description_override="Retrieve user's loan details",
)


# 5. Triage Agent (Main Controller)
triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "You are a bank assistant. "
        "User may ask for balance, transactions, or loan details. "
        "Decide which sub-agent to hand off to."
    ),
    handoffs=[handoff_balance, handoff_transaction, handoff_loan],
    model=model,
)

# 6. Runner Function
async def run_bank_agent(prompt: str):
    result = await Runner.run(
        starting_agent=triage_agent,
        input=prompt,
        context=None
    )
    print("=== FINAL OUTPUT ===")
    print(result.final_output)

# 7. Console Interface
if __name__ == "__main__":
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting Bank Agent...")
            break
        asyncio.run(run_bank_agent(user_input))
