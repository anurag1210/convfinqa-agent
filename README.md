# ConvFinQA Assignment


Thank you for taking the time to do this assignment! Please see the [main Notion page](https://tomoroai.notion.site/Technical-Assignment-1fa0de3387ea80debb36cda4ae41e93d) for the full instructions. 


We have cleaned up the dataset; please see `dataset.md` for more information. We recommend you use this version of the data for the assignment, as it will save you a lot of time. If you have any questions, please don't hesitate to ask your point of contact. 


Good luck! 

## Get started
### Prerequisites
- Python 3.12+
- [UV environment manager](https://docs.astral.sh/uv/getting-started/installation/)

### Setup
1. Clone this repository
2. Use the UV environment manager to install dependencies:

```bash
# install uv
brew install uv

# set up env
uv sync

# add python package to env
uv add <package_name>
```

### [optional] Use CLI to chat

We have created a boilerplate cli app using [typer](https://typer.tiangolo.com/) (sister of fastapi, built on click) so there is a simple chat interface, which you can extend to meet your needs if you so choose.  By default the chat responds with a standard message as shown below.


We've installed the app as a script, so you can run it with:
```bash 
uv run main
```
or you can use the longer form:
```bash
uv run python src/main.py
```

How to *chat*:
```bash
uv run main chat <record_id> 
```
[![Chat](figures/chat_example.png)](figures/chat.png)  

## Submission 
Please make a submission branch & make a PR to main. The PR should contain: 


- A solution to the main task
- A report summarising your findings. We have sketched out a template for you in `REPORT.md`, but you can use any other setup (like LaTeX) if you prefer.
- Please send a link to the PR to [recruitment@tomoro.ai](mailto:recruitment@tomoro.ai) with the subject `submission: <your name>`.
  
NOTE: Please DO NOT merge any of your submission to main, all of your work should be on your branch `submission`. 


**Please let us know if you used any AI tools to help generate code for your assignment.**
Using AI-powered IDEs or coding assistants is acceptable, as these are commonly used in real-world environments, and this assignment is intended to reflect that. If you’ve used AI tools to help you write code or your report, or any other part of your process, we ask that you disclose how and where you used them. This isn’t to catch you out. It’s an opportunity to show that you understand how to use these tools effectively and responsibly as part of your workflow.

## Solution

### Architecture

A conversational financial QA agent built with LangGraph and tool-augmented reasoning to answer multi-hop numerical questions over financial documents.

START → retrieve_context → generate_answer → END

- **Stateful conversation history** — each Q&A pair is carried forward in agent state, enabling multi-hop reasoning where Q2 can reference the Q1 answer
- **Tool-augmented arithmetic** — LLM is bound to five calculator tools (`add`, `subtract`, `multiply`, `divide`, `percentage_change`); arithmetic is never computed in the model's head
- **Temperature 0** — deterministic, reproducible outputs for financial data

### Project Structure

src/
├── agent/          # LangGraph agent orchestration
├── data/           # Dataset loading and formatting
├── tools/          # Calculator and retriever tools
└── evaluation/     # Metrics and evaluation pipeline

---

## Running the Solution

**CLI (conversational mode):**
```bash
uv run main chat "Single_JKHY/2009/page_28.pdf-3"
```

**Streamlit UI:**
```bash
streamlit run app.py
```

**Run Evaluation:**
```bash
uv run python src/evaluation/metrics.py
```

---

## Evaluation Results

Evaluated on the first 50 records of the dev split (421 total, 185 questions):

| Metric | Value |
|---|---|
| Overall accuracy | **70.8%** |
| Exact matches | 106 / 185 |
| Numerical matches | 128 / 185 |

Two metrics are used because the dataset contains both simple lookups (`206588`) and calculated answers (`14.1%`) where rounding differences would fail an exact match.

See `REPORT.md` for full failure analysis and methodology.

---

## Design Notes

### Chunking Strategy

Each ConvFinQA record is self-contained at approximately 500–1000 tokens — within GPT-4o-mini's context window. No additional chunking was required as the dataset structure already provides natural document boundaries via `pre_text`, `table`, and `post_text` fields. Splitting records further would break the relationship between these components.

### Data Quality

Some records contain PDF extraction artifacts such as concatenated date references (e.g. `31mar201122064257`). These are present in the raw dataset and represent a known data quality limitation. A text normalisation step to clean such artifacts is noted as future work.

---

## AI Tools Disclosure

As requested, here is a full disclosure of AI tool usage in this assignment:

- **Claude (Anthropic)** was used as a coding assistant throughout — for architecture decisions, debugging, prompt engineering iterations, and drafting this report. All code was reviewed, understood, and validated by me before inclusion.
- **GPT-4o-mini** (via the OpenAI API) is used at runtime as the LLM backbone of the agent itself.

The core engineering decisions — architecture design, failure analysis, prompt iteration strategy, and evaluation methodology — were my own. AI tools accelerated implementation but did not substitute for understanding.

---

## Submission

Branch: `submission` — PR to `main`.

Questions: [recruitment@tomoro.ai](mailto:recruitment@tomoro.ai) — subject: `submission: Anurag Gupta`

### Example conversation

![Chat example](figures/chat_example_Anurag.png)