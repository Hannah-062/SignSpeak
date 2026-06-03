from groq import Groq
import os

# Define the scenarios/expected sentences
SCENARIOS = [
    # Scenario 1 — Hospital (Patient)
    "I am not feeling well",
    "I have pain",
    "I need water",
    "Please help me",
    "I need a doctor",

    # Scenario 1 — Hospital (Nurse)
    "Where is the pain?",
    "Do you need medicine?",

    # Scenario 1 — Patient continued
    "Help me",
    "It is urgent",
    "Call my family",

    # Scenario 2 — Bus Stand / Public Place
    "Where is the bus stop?",
    "Where is this bus go?",
    "Can you help me?",
    "I need water",

    # Scenario 2 — If lost
    "my phone is miss",
    "Help me",

    # Scenario 3 — Emergency
    "Help me",
    "I am in danger",
    "Come fast",
    "Call the police",
    "Call the doctor",
    "It is urgent",
]

import json

def correct_sentence_with_llm(word_conf_list):
    """
    word_conf_list: [(word, confidence), ...]
    Returns: Dict with keys 'english', 'hindi', 'malayalam'
    """
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    
    # Default fallback
    raw_sentence = " ".join([w[0] for w in word_conf_list])
    fallback = {
        "english": raw_sentence,
        "hindi": raw_sentence, 
        "malayalam": raw_sentence
    }

    if not GROQ_API_KEY:
        print("GROQ_API_KEY not set. Returning raw words.")
        return fallback

    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        
        # Construct a clear prompt with the scenarios
        scenarios_text = "\n".join([f"- {s}" for s in SCENARIOS])
        
        prompt = f"""
You are an intelligent Sign Language Translator.
Your task is to interpret the output from a sign language recognizer and match it to one of the predefined phrases, OR provide a correct natural English sentence if no match is found.

Then, TRANSLATE the final sentence into Hindi and Malayalam.

Input Words (with confidence scores):
{word_conf_list}

Predefined Phrases (Scenarios):
{scenarios_text}

Rules:
1. **Match a Phrase**: If the input words strongly suggest one of the Predefined Phrases (even if only 1-2 keywords match, e.g. "pain" -> "I have pain"), use that EXACT phrase as the base.
2. **Prioritize High Confidence**: Pay more attention to words with high confidence (>0.7).
3. **No Match?**: If the input does not match any predefined phrase well, convert the input words into a natural, grammatically correct English sentence.
4. **Output Format**: Output purely valid JSON with the following keys:
   - "english": The corrected English sentence.
   - "hindi": The Hindi translation (in Hindi script).
   - "malayalam": The Malayalam translation (in Malayalam script).

Example JSON Output:
{{
  "english": "I have pain",
  "hindi": "मुझे दर्द हो रहा है",
  "malayalam": "എനിക്ക് വേദനയുണ്ട്"
}}

Output ONLY the JSON.
"""

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content.strip()
        return json.loads(content)

    except Exception as e:
        print(f"LLM Error: {e}")
        return fallback