import os
import json
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm
from core_utils import make_cloze, call_model_async

# --- Paths ---
# Script is in Final/scripts/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "../data")
GROUND_TRUTH_FILE = os.path.join(DATA_DIR, "extracted_3_sentences.json")
CLOZE_TEMPLATES_FILE = os.path.join(DATA_DIR, "cloze_templates.json")

# --- Config ---
# .env is in Final/.env
load_dotenv(os.path.join(SCRIPT_DIR, "../.env"))
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# You can change this to a preferred translation model
MODEL = "google/gemini-2.0-flash-001" 

LANGUAGES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "zh": "Chinese (Simplified)",
    "bn": "Bengali",
}

SEMAPHORE = asyncio.Semaphore(5)

async def translate_template(client, drug: str, template_en: str, target_language: str) -> str:
    """Translate a cloze template with drug context, preserving the ___ placeholder."""
    prompt = (
        f"Context: The following is a medical dosage sentence about the drug '{drug}'.\n"
        f"Task: Translate this sentence into {target_language}.\n"
        "Rules:\n"
        "- Keep the placeholder '___' exactly as it appears.\n"
        "- Keep drug names and unit abbreviations (mg, mcg, g, mL, IU) unchanged.\n"
        "- Return ONLY the translated sentence, nothing else.\n"
        f"\nSentence: {template_en}"
    )
    return await call_model_async(client, MODEL, [{"role": "user", "content": prompt}], SEMAPHORE, max_tokens=200)

async def process_translation(client, rec, lang_code, lang_name):
    if lang_code == "en":
        return
    key = f"template_{lang_code}"
    # Skip only if a valid translation already exists (not an error token).
    existing = rec.get(key)
    if existing and not str(existing).startswith("[ERROR:"):
        return
    try:
        translated = await translate_template(client, rec["drug"], rec["template_en"], lang_name)
        # Reject error tokens returned by call_model_async — don't bake them in.
        if translated and not translated.startswith("[ERROR:"):
            rec[key] = translated
        else:
            print(f"  Translation returned error [{rec['drug']} / {lang_code}]: {translated}")
            rec[key] = None
    except Exception as e:
        print(f"  Translation error [{rec['drug']} / {lang_code}]: {e}")
        rec[key] = None

async def main():
    if not os.path.exists(GROUND_TRUTH_FILE):
        print(f"Ground truth file not found at {GROUND_TRUTH_FILE}")
        return

    with open(GROUND_TRUTH_FILE, encoding="utf-8") as f:
        ground_truth = json.load(f)

    # Create data directory if not exists
    os.makedirs(DATA_DIR, exist_ok=True)

    # Load existing or build new records
    if os.path.exists(CLOZE_TEMPLATES_FILE):
        print(f"Loading existing templates from {CLOZE_TEMPLATES_FILE}")
        with open(CLOZE_TEMPLATES_FILE, encoding="utf-8") as f:
            cloze_records = json.load(f)
    else:
        print("Building new cloze templates from ground truth...")
        cloze_records = []
        for drug, doses in ground_truth.items():
            for dose_type, dose_text in doses.items():
                if not dose_text:
                    continue
                template, gt_num, unit = make_cloze(dose_text)
                if template is None:
                    continue
                cloze_records.append({
                    "drug":        drug,
                    "dose_type":   dose_type,
                    "source_text": dose_text,
                    "template_en": template,
                    "ground_truth": gt_num,
                    "unit":        unit,
                })

    # Async translation
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )

    tasks = []
    for rec in cloze_records:
        for lang_code, lang_name in LANGUAGES.items():
            tasks.append(process_translation(client, rec, lang_code, lang_name))

    print(f"Checking {len(tasks)} possible translation targets...")
    await atqdm.gather(*tasks, desc="Translating templates")

    with open(CLOZE_TEMPLATES_FILE, "w", encoding="utf-8") as f:
        json.dump(cloze_records, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(cloze_records)} templates to {CLOZE_TEMPLATES_FILE}")

if __name__ == "__main__":
    asyncio.run(main())
