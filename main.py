import os
import pandas as pd
import json
import ulid
import re
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import Langfuse, observe
from langfuse.langchain import CallbackHandler

# 1. Load Environment Variables
load_dotenv()

# 2. Setup OpenRouter LLM and Langfuse
model = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model="gpt-4o-mini",
    temperature=0.0, 
)

langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse")
)

def generate_session_id():
    team = os.getenv("TEAM_NAME", "my-team").replace(" ", "-")
    return f"{team}-{ulid.new().str}"

def clean_html(raw_html):
    cleanr = re.compile('<.*?>')
    cleantext = re.sub(cleanr, '', raw_html)
    return re.sub(r'\s+', ' ', cleantext).strip()

def invoke_langchain(model, prompt, langfuse_handler, session_id):
    messages = [
        SystemMessage(content="""You are an elite fraud detection AI for MirrorPay. 
        Analyze the transaction, user profile, and recent events (SMS/Mails/Locations). 
        Look for: 
        1. Phishing: Did the user recently receive an SMS/Email with a suspicious link urging them to act, followed shortly by this transaction?
        2. Impossible travel: Physical payment far from the last known location. Check emails for flight/train tickets; if they booked travel, it is legit.
        3. Disguised Transfers: Fraudsters often disguise stolen funds with descriptions like 'Rent', 'Tax', or 'Invoice'. Do not trust the transaction description blindly if locations or emails indicate an attack.
        
        Return ONLY the word 'FRAUD' or 'LEGIT'. Do not include any other text."""),
        HumanMessage(content=prompt)
    ]
    response = model.invoke(messages, config={
        "callbacks": [langfuse_handler],
        "metadata": {"langfuse_session_id": session_id},
    })
    return response.content.strip().upper()

@observe()
def evaluate_transaction(session_id, model, txn_data, user_data, recent_locs, recent_mails, recent_sms):
    langfuse_handler = CallbackHandler()
    
    prompt = f"""
    Evaluate if this transaction is fraudulent.
    
    --- TRANSACTION DETAILS ---
    {json.dumps(txn_data, indent=2)}
    
    --- SENDER PROFILE ---
    {json.dumps(user_data, indent=2)}
    
    --- RECENT LOCATIONS ---
    {json.dumps(recent_locs, indent=2)}
    
    --- RECENT EMAILS ---
    {json.dumps(recent_mails, indent=2)}
    
    --- RECENT SMS ---
    {json.dumps(recent_sms, indent=2)}
    
    Is this FRAUD or LEGIT?
    """
    
    return invoke_langchain(model, prompt, langfuse_handler, session_id)

def main():
    session_id = generate_session_id()
    print(f"Started Session ID: {session_id}")
    
    dataset_path = "The Truman Show - validation" 
    
    print("Loading datasets...")
    transactions_df = pd.read_csv(f"{dataset_path}/transactions.csv")
    
    with open(f"{dataset_path}/users.json", "r", encoding="utf-8") as f:
        users = json.load(f)
        users_dict = {u['iban']: u for u in users}
        
    with open(f"{dataset_path}/locations.json", "r", encoding="utf-8") as f:
        locations = json.load(f)
        
    with open(f"{dataset_path}/mails.json", "r", encoding="utf-8") as f:
        mails = json.load(f)
        
    with open(f"{dataset_path}/sms.json", "r", encoding="utf-8") as f:
        sms = json.load(f)

    print("Pre-processing relationships and cleaning text...")
    user_mails = {u['iban']: [] for u in users}
    user_sms = {u['iban']: [] for u in users}
    
    for u in users:
        full_name = f"{u['first_name']} {u['last_name']}".lower()
        first_name = u['first_name'].lower()
        
        for m in mails:
            mail_content = m.get('mail', '')
            if isinstance(mail_content, list):
                mail_content = " ".join(str(item) for item in mail_content)
            else:
                mail_content = str(mail_content)
                
            if full_name in mail_content.lower() or first_name in mail_content.lower():
                cleaned_mail = m.copy()
                cleaned_mail['mail'] = clean_html(mail_content)
                user_mails[u['iban']].append(cleaned_mail)
                
        for s in sms:
            sms_content = s.get('sms', '')
            if isinstance(sms_content, list):
                sms_content = " ".join(str(item) for item in sms_content)
            else:
                sms_content = str(sms_content)
                
            if first_name in sms_content.lower() or full_name in sms_content.lower():
                user_sms[u['iban']].append(s)

    loc_dict = {}
    for l in locations:
        loc_dict.setdefault(l['biotag'], []).append(l)

    fraudulent_transaction_ids = []
    print(f"Processing {len(transactions_df)} transactions...")
    
    for index, row in transactions_df.iterrows():
        txn_id = row['transaction_id']
        sender_iban = row['sender_iban']
        sender_id = row['sender_id']
        
        amount = row.get('amount', 0)
        txn_type = row.get('transaction_type', '')
        
        # Only skip very small, low-risk recurring debits now. Let the AI check everything else!
        is_small_debit = amount < 40 and txn_type == 'direct debit'
        
        if is_small_debit:
            print(f"✅ Auto-Legit (Rule Check): {txn_id}")
            continue

        user_context = users_dict.get(sender_iban, {})
        
        try:
            txn_time = datetime.fromisoformat(row['timestamp'])
        except ValueError:
            txn_time = datetime.now()

        user_locs = [
            loc for loc in loc_dict.get(sender_id, [])
            if datetime.fromisoformat(loc['timestamp']) <= txn_time
        ]
        
        recent_mails = user_mails.get(sender_iban, [])
        recent_sms = user_sms.get(sender_iban, [])
        
        decision = evaluate_transaction(
            session_id=session_id,
            model=model,
            txn_data=row.to_dict(),
            user_data=user_context,
            recent_locs=user_locs[-3:], 
            recent_mails=recent_mails,
            recent_sms=recent_sms
        )
        
        if "FRAUD" in decision:
            print(f"🚨 FRAUD DETECTED: {txn_id}")
            fraudulent_transaction_ids.append(txn_id)
        else:
            print(f"✅ Legit: {txn_id}")
            
    output_filename = f"output_{dataset_path.replace(' ', '_')}.txt"
    with open(output_filename, "w") as f:
        for tid in fraudulent_transaction_ids:
            f.write(f"{tid}\n")
            
    print(f"\nDone! Saved {len(fraudulent_transaction_ids)} fraudulent IDs to {output_filename}")
    print(f"Your Langfuse Session ID is: {session_id}")
    
    langfuse_client.flush()

if __name__ == "__main__":
    main()