# Week 10 – BERT vs GPT-2 vs FLAN-T5: Transformer Comparison

## Objective

To compare three different Transformer architectures — Encoder-only, Decoder-only, and Encoder-Decoder — using practical Natural Language Processing (NLP) tasks.

The experiment evaluates how BERT, GPT-2, and FLAN-T5 handle fill-in-the-blank, sentence continuation, and text summarization.

## Technologies Used

- Python
- Hugging Face Transformers
- PyTorch

## Models Used

| Model | Architecture | Main Capability |
|---|---|---|
| BERT (`bert-base-uncased`) | Encoder-only | Masked word prediction and contextual understanding |
| GPT-2 (`gpt2`) | Decoder-only | Autoregressive text generation |
| FLAN-T5 (`google/flan-t5-small`) | Encoder-Decoder | Instruction-following text generation |

## Tasks Performed

### Task A – Fill in the Missing Word

Input sentence:

`The student studied hard for the ____.`

- **BERT:** Predicts possible missing words using the `[MASK]` token.
- **GPT-2:** Continues the sentence by predicting subsequent tokens.
- **FLAN-T5:** Follows the instruction to fill in the missing word.

BERT displays its top five predictions along with their probability scores.

### Task B – Continue the Sentence

Input:

`Artificial Intelligence is transforming education because`

- **BERT:** Provides contextual representations but is not designed for open-ended text generation.
- **GPT-2:** Generates a continuation using autoregressive text generation.
- **FLAN-T5:** Generates a continuation based on the given instruction.

### Task C – Text Summarization

Input paragraph:

`Artificial Intelligence helps teachers prepare learning materials, assess student performance, provide personalized feedback, and support students with different learning needs.`

- **BERT:** Standard BERT is not designed for direct generative summarization.
- **GPT-2:** Attempts summarization through text generation.
- **FLAN-T5:** Performs summarization using an instruction-based prompt.

## Key Concepts

### 1. Encoder-only Architecture
BERT uses bidirectional attention to understand the context of words from both directions.

### 2. Decoder-only Architecture
GPT-2 uses causal attention and predicts the next token based on previously generated tokens.

### 3. Encoder-Decoder Architecture
FLAN-T5 uses an encoder to understand the input and a decoder to generate the output.

## Important Parameters

- GPT-2 generation: `max_new_tokens`
- GPT-2 sampling: `do_sample`
- Temperature: `0.8`
- Top-p sampling: `0.9`
- BERT predictions: `top_k=5`
- FLAN-T5 generation: `max_new_tokens`

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

The pretrained models are downloaded automatically if they are not already available locally.

## Observations

1. BERT is suitable for masked word prediction and contextual understanding.
2. GPT-2 generates text by predicting one token at a time.
3. FLAN-T5 follows natural-language instructions for different NLP tasks.
4. Different Transformer architectures are designed for different purposes.
5. Model outputs may vary depending on the prompt and generation settings.

## Outcome

Successfully compared BERT, GPT-2, and FLAN-T5 across three NLP tasks and explored the differences between Encoder-only, Decoder-only, and Encoder-Decoder Transformer architectures.
