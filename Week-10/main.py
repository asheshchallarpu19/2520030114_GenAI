from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

print("=" * 75)
print("       BERT vs GPT-2 vs FLAN-T5: TRANSFORMER COMPARISON")
print("=" * 75)

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------

print("\nLoading models... Please wait.")

# BERT: Encoder-only
bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

# GPT-2: Decoder-only
gpt2 = pipeline(
    "text-generation",
    model="gpt2"
)

# FLAN-T5: Encoder-Decoder
flan_tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("\nAll three models loaded successfully!")


# -------------------------------------------------
# FLAN-T5 GENERATION FUNCTION
# -------------------------------------------------

def flan_generate(prompt, max_new_tokens=40):

    inputs = flan_tokenizer(
        prompt,
        return_tensors="pt"
    )

    outputs = flan_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens
    )

    result = flan_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return result


# -------------------------------------------------
# TASK A: FILL IN THE MISSING WORD
# -------------------------------------------------

print("\n\nTASK A: FILL IN THE MISSING WORD")

bert_input = "The student studied hard for the [MASK]."

print("\nBERT:")
for result in bert(bert_input, top_k=5):
    print(
        result["token_str"],
        ":",
        round(result["score"], 4)
    )

print("\nGPT-2:")
gpt2_input = "The student studied hard for the"

print(
    gpt2(
        gpt2_input,
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]
)

print("\nFLAN-T5:")
print(
    flan_generate(
        "Fill in the blank: The student studied hard for the ____.",
        max_new_tokens=20
    )
)


# -------------------------------------------------
# TASK B: CONTINUE THE SENTENCE
# -------------------------------------------------

print("\n\nTASK B: CONTINUE THE SENTENCE")

sentence = (
    "Artificial Intelligence is transforming education because"
)

print("\nBERT:")
print("BERT is not designed for open-ended text generation.")
print("It produces contextual representations.")

print("\nGPT-2:")
print(
    gpt2(
        sentence,
        max_new_tokens=35,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]
)

print("\nFLAN-T5:")
print(
    flan_generate(
        "Continue this sentence: " + sentence,
        max_new_tokens=40
    )
)


# -------------------------------------------------
# TASK C: SUMMARIZATION
# -------------------------------------------------

print("\n\nTASK C: SUMMARIZATION")

paragraph = (
    "Artificial Intelligence helps teachers prepare learning materials, "
    "assess student performance, provide personalized feedback, and "
    "support students with different learning needs."
)

print("\nBERT:")
print("Standard BERT is not a text summarization generator.")

print("\nGPT-2:")
print(
    gpt2(
        "Summarize this paragraph: " + paragraph +
        "\nSummary:",
        max_new_tokens=45,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]
)

print("\nFLAN-T5:")
print(
    flan_generate(
        "Summarize this paragraph: " + paragraph,
        max_new_tokens=45
    )
)

print("\n\nEXPERIMENT COMPLETED!")