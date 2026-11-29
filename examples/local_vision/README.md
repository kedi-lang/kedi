# Local vision

Read receipt images with models that run on your machine, then check them with ordinary
Kedi and Python logic. After a one-time download, nothing leaves the machine.

There are two programs:

- **`receipts.kedi`** reads the writing with Cactus Mirage, a 21 MB text reader, and
  parses it.
- **`receipt_record.kedi`** asks a vision-language model for a typed `Receipt`. The same
  program runs on Qwen3-VL-2B locally and on a cloud model; see
  [One program, local and cloud](#one-program-local-and-cloud).

## Reading text with Mirage

[`receipts.kedi`](receipts.kedi) passes the image as a reference,
`[writing] << Read the writing in <<photo>>.`, so the model gets the image itself. It then
parses the lines into items and a total, and checks that the items add up to that total.
The model only reads. Parsing and the check are deterministic, so a misread shows up as a
failed check, not as a plausible wrong number.

[`vision_model.py`](vision_model.py) wraps [Cactus
Mirage](https://huggingface.co/Cactus-Compute/mirage) as a LangChain chat model:

- **Images in.** Its profile declares `image_inputs`, so Kedi's LangChain adapter sends the
  image as an image part.
- **Text out.** Mirage returns each text region with a box, and the wrapper puts the regions
  in reading order, one line per row.
- **No tools or typed output.** The profile also declares `tool_calling: False`, so Kedi
  offers the reader no tools. A typed capture or a program tool fails with a clear error.

| Model | Package | License | Download |
|---|---|---|---|
| Cactus Mirage | `cactus-compute==4.2.7` | Apache 2.0 | 21 MB of weights, plus the Cactus engine |

The six receipts in [`receipts/`](receipts) are synthetic, and
[`make_receipts.py`](make_receipts.py) draws them with the font bundled with Pillow
(Aileron, SIL Open Font License). [`receipts/truth.json`](receipts/truth.json) holds the
expected text, items and total for each one. The bakery receipt's printed total is wrong
on purpose.

### Setup

```bash
uv venv .venv-local && source .venv-local/bin/activate
uv pip install -e ".[langchain]" -r examples/local_vision/requirements.txt
python -c "import os; os.environ['CACTUS_TELEMETRY']='0'; from cactus import Mirage; Mirage()"
```

The last line downloads the engine and the weights once, into `~/.cache/cactus`.

`vision_model.py` sets `CACTUS_TELEMETRY=0` and `DO_NOT_TRACK=1` before Cactus loads.

### Run

```bash
python examples/local_vision/score.py
```

For each receipt, `score.py` reports:

- the character error rate of what Mirage read, against the expected text;
- whether the parsed merchant, items and total match;
- whether the add-up check agrees with the truth.

It writes `examples/local_vision/out/report.json`.

### Results

Measured on 2026-11-26, on an Apple M1 with 8 GB of RAM and Python 3.12. Outbound
networking was denied with `sandbox-exec -p '(version 1)(allow default)(deny network*)'`.

| Measure | Result |
|---|---|
| Mean character error rate | 0.002 |
| Merchant | 6/6 |
| Items | 5/6 |
| Total | 6/6 |
| Add-up check agrees with the truth | 6/6, including the bakery's wrong total |
| Latency per image (median) | 0.15 s |
| Load from cache | 0.1 s; the first load, with its download, took 6.6 s |
| Peak process memory | 267 MB |

The one item error is "Vitamin C", read as "VitaminC": Mirage dropped the space. The sum
still matched, so the check passed.

### What Mirage is, and is not

Mirage is a vision model with several outputs: scene, objects, text, masks, relations, and
form fields (an enum choice, a bounded integer, a short string or a box). Three things we
found matter for this example:

- **Ask for the text section.** Without `sections=["text"]`, Mirage decides what to return
  for each image. On these receipts it sometimes returned only object boxes and no text.
- **Forms do not read receipts.** A form asking for the shop type (an enum), the item count
  (an integer) or the shop name (a string) came back empty or wrong on every receipt. Forms
  are for questions about a photo, such as which sign is shown.
- **Reading is the model's job here; deciding is not.** The 34 MB Needle 3 model from
  [Local extraction](../local_extraction/README.md) was tried on Mirage's text. It named the
  merchant correctly but chose the TOTAL line on only 1 of 4 receipts, so the program
  parses the lines itself.

Mirage reads Latin script only.

## One program, local and cloud

[`receipt_record.kedi`](receipt_record.kedi) has three steps:

1. **Read.** `[receipt: Receipt] << Read the receipt in <<photo>>.` asks for a typed record:
   the merchant, every item with its price, and the printed total.
2. **Check.** `adds_up` checks that the items add up to the total. A receipt that does not
   goes to a person, whether the model misread it or the shop misprinted it.
3. **No artifacts.** The program turns Kedi's artifact tools off with `> artifacts:` and
   `enabled: false`, because nothing in it is large. When the tools were offered,
   Qwen3-VL-2B called `read_artifact` until its retries ran out, on every receipt.

The local model is [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF)
(Apache 2.0), served by llama.cpp's `llama-server`, an OpenAI-compatible server. Kedi reaches
it through its Pydantic adapter with Pydantic AI's OpenAI chat model, so the example adds no
model wrapper.

| Model | Runtime | License | Download |
|---|---|---|---|
| Qwen3-VL-2B-Instruct, Q4_K_M, pinned revision | llama.cpp `llama-server` (build 6970) | Apache 2.0 | 1,056 MB model + 424 MB image projector |

### Setup

```bash
uv venv .venv-local && source .venv-local/bin/activate
uv pip install -e .                    # compare.py needs only Kedi
brew install llama.cpp                 # or a release build from github.com/ggml-org/llama.cpp
uvx --from huggingface_hub hf download Qwen/Qwen3-VL-2B-Instruct-GGUF \
    Qwen3VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
    --revision 52d6c8ffea26cc873ac5ad116f8631268d7eb503
```

The files land in `~/.cache/huggingface/hub`. Homebrew installs the current llama.cpp, which
is newer than build 6970, the one measured here. For the cloud comparison, also run
`uv pip install "pydantic-ai-slim[google]"` and set `GOOGLE_API_KEY`.

### Run

```bash
M=~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct-GGUF/snapshots/52d6c8ffea26cc873ac5ad116f8631268d7eb503
llama-server -m $M/Qwen3VL-2B-Instruct-Q4_K_M.gguf --mmproj $M/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
    --alias qwen3-vl-2b --host 127.0.0.1 --port 8092 -c 8192 --jinja
python examples/local_vision/compare.py --local http://127.0.0.1:8092/v1
python examples/local_vision/compare.py --cloud google:gemini-3.5-flash-lite --delay 5
```

`compare.py` reads every receipt 3 times and writes `out/compare_local.json` or
`out/compare_cloud.json`. It reports:

- runtime failures, apart from the model's answers;
- schema validity, on the first attempt and after any retry;
- per-field accuracy and task completion;
- whether the add-up check agrees with the truth;
- consistency across runs and latency.

The cloud run is an explicit comparison, never a fallback.

### Results

Measured on 2026-11-26, on an Apple M1 with 8 GB of RAM. For the local leg, `llama-server`
and `compare.py` both ran with outbound networking denied:

```
sandbox-exec -p '(version 1)(allow default)(deny network*)
                 (allow network* (local ip "localhost:*"))
                 (allow network* (remote ip "localhost:*"))'
```

| Measure | Qwen3-VL-2B, local | `gemini-3.5-flash-lite`, cloud |
|---|---|---|
| Runtime failures | 0/18 | 0/18 |
| Schema-valid answers | 18/18, all on the first attempt | 18/18, 17 on the first attempt |
| Merchant, items, total | 18/18 each | 18/18 each |
| Add-up check agrees with the truth | 18/18, including the bakery's wrong total | 18/18 |
| Identical answers across the 3 runs | 6/6 receipts | 6/6 receipts |
| Latency per receipt (median) | 3.8 s | 3.6 s |
| Model load from cache | 1.7 s | none |
| Server memory | 2.4 GiB maximum resident, 1.5 GiB peak footprint | none |

Qwen3-VL-2B read "Vitamin C" with its space, which Mirage dropped. Mirage is still about 25
times faster (0.15 s) and peaks at 267 MB, so it suits plain text reading where a 2B model
is too heavy.

These are six clean, synthetic receipts. They show that the program, the type and the check
carry over unchanged between backends. They do not show how either model handles photos of
real receipts.

### Two receipts: the same purchase?

[`same_purchase.kedi`](same_purchase.kedi) compares two receipt images:

- **The question.** `[match: Match] << Do the receipts <<first>> and <<second>> show the
  same shop and the same total?` asks for two booleans.
- **The decision.** The program calls a pair a duplicate only when both are true.
- **The same receipt twice.** Three of the six pairs in [`pairs.py`](pairs.py) give one
  receipt as both images. Kedi attaches the same content once, and the prompt names it
  `first` twice. The model must recognize one image under both names; a test checks
  exactly what reaches the model in both cases.

```bash
python examples/local_vision/pairs.py --local http://127.0.0.1:8092/v1
python examples/local_vision/pairs.py --cloud google:gemini-3.5-flash-lite --delay 5
```

| Measure, 3 runs of 6 pairs | Qwen3-VL-2B, local | `gemini-3.5-flash-lite`, cloud |
|---|---|---|
| Runtime failures | 0/18 | 0/18 |
| Schema-valid answers | 18/18 | 18/18 |
| Same shop, same total | 18/18 each | 18/18 each |
| Identical answers across the 3 runs | 6/6 pairs | 6/6 pairs |
| Latency per pair (median) | 2.3 s | 1.6 s |

The local leg ran under the same network-denied sandbox as above. As with single receipts,
these clean synthetic images show that the program carries over, not how the models handle
photographs.

### A conversation: what each reference sends

[`follow_up.kedi`](follow_up.kedi) holds a conversation about two receipts with
`> history: enabled`. Each turn sends something different:

| Turn | Source | What the model receives |
|---|---|---|
| 1 | `[receipt: Receipt] << Read the receipt in <<photo>>.` | the image, named `photo`, and the text |
| 2 | `[priciest] << Which item on <<photo>> cost the most? ...` | text only: the conversation already holds `photo`, so Kedi writes its name and does not attach it again |
| 3 | ``[count: int] << How many items did the customer buy at <`receipt.merchant`>?`` | text only: `<...>` renders the shop's name into the prompt |
| 4 | `[photo] := `second`` then `<<photo>>` again | the second image, under a new name, `photo_2` |

So `<...>` always renders text and `<<...>>` always carries a reference. The reference is
attached the first time the conversation sees that content. A rebound name gets a new
name, so `photo` never means two images. A test checks exactly what each turn sends.
Not sending the image again saves its upload, but the model still reads the whole
conversation on every turn: a repeated reference is not free.

```bash
python examples/local_vision/conversation.py --local http://127.0.0.1:8092/v1
python examples/local_vision/conversation.py --cloud google:gemini-3.5-flash-lite --delay 25
```

Measured on 2026-11-29, 3 runs of 3 conversations, with the local leg under the
network-denied sandbox above. Each conversation is scored on all four answers:

| Measure | Qwen3-VL-2B, local | `gemini-3.5-flash-lite`, cloud |
|---|---|---|
| Runtime failures | 0/9 | 1/9, a free-tier rate limit (429) |
| First receipt read right | 9/9 | 8/9 |
| Priciest item, from the image in history | 9/9 | 8/9 |
| Item count, from the rendered shop name | 9/9 | 8/9 |
| Rebound receipt read right | 9/9 | 8/9 |
| Identical answers across the 3 runs | 3/3 conversations | 3/3 conversations |
| Latency per conversation of 4 turns (median) | 12.5 s | 3.9 s |

Every conversation that got an answer was right on every turn. The cloud's one failure is
its free tier's per-minute limit: a conversation makes four requests in a few seconds.

### Receipts as PDFs: native reading and preprocessing

A model either reads a PDF itself, or it gets something it can read, prepared beforehand.
[`pdf_receipt.kedi`](pdf_receipt.kedi) takes either, as `Media`, and
[`documents.py`](documents.py) decides which to send:

- **Native.** Gemini reads PDFs, so the cloud leg sends each PDF itself.
- **Preprocessed.** Qwen3-VL reads only images. The local leg first renders the PDF's page
  to a PNG at 144 dpi with `pypdfium2`, and the program receives that image. This is a step
  of its own, in Python, before the call: the model never sees the PDF.

Sent as is, the PDF fails at the local server: `llama-server` answers
`500: unsupported content[].type`. Kedi cannot catch this before the call. An
OpenAI-compatible server is an OpenAI provider to Kedi, and OpenAI takes PDFs.

[`make_pdfs.py`](make_pdfs.py) writes the six receipts as one-page PDFs with a text layer,
from `receipts/truth.json`, so each PDF says what its image shows.

```bash
uv pip install pypdfium2==4.30.0 pillow   # for the local leg's rendering
python examples/local_vision/make_pdfs.py
python examples/local_vision/documents.py --local http://127.0.0.1:8092/v1
python examples/local_vision/documents.py --cloud google:gemini-3.5-flash-lite --delay 8
```

Measured on 2026-11-29, 3 runs of the 6 PDFs, with the local leg under the network-denied
sandbox:

| Measure | Qwen3-VL-2B, local, rendered page | `gemini-3.5-flash-lite`, cloud, PDF |
|---|---|---|
| Runtime failures | 0/18 | 0/18 |
| Schema-valid answers | 18/18 | 18/18 |
| Merchant, items, total | 18/18 each | 18/18 each |
| Rendering the page (median) | 27 ms | none |
| Latency per receipt (median) | 5.1 s | 0.9 s |

These PDFs are clean and generated, with one short page each. They show where the
preprocessing goes and that the program does not change. They do not show how either path
handles scanned or long documents.

### Cactus Engine

We tried Cactus Engine first, the Cactus runtime for vision-language models, and it did
not work here:

- **It cannot load the published models.** `cactus-engine` 2.2.2, the only release, rejects
  the vision-language bundles now published at huggingface.co/Cactus-Compute as "not a
  valid v2 Cactus bundle". That covers both the `-cq` archives and the older `int4`
  archives.
- **It sends requests to the cloud by default.** `cactus serve` hands low-confidence
  completions to Cactus's cloud unless it gets `--no-cloud-handoff`
  (`CACTUS_DISABLE_CLOUD_HANDOFF=1`). It also sends telemetry unless it gets
  `--no-cloud-tele` (`CACTUS_NO_CLOUD_TELE=1`). An offline setup with it needs both.
- **It conflicts with `cactus-compute`.** Both packages install the `cactus` module, so they
  need separate environments.

## Files

| File | Purpose |
|---|---|
| `receipts.kedi` | the Mirage program: read, parse, check |
| `vision_model.py` | Mirage as a LangChain chat model that reads text |
| `score.py` | score the Mirage program against the ground truth |
| `receipt_record.kedi` | the shared program: a typed `Receipt` from a vision-language model, then the check |
| `compare.py` | run the shared program locally or on a cloud model, and score it |
| `same_purchase.kedi` | compare two receipt images, then decide if they are a duplicate |
| `pairs.py` | run the comparison on six pairs, locally or on a cloud model |
| `follow_up.kedi` | a conversation about two receipts: references across history, and a rebound image |
| `conversation.py` | run the conversation on three pairs, locally or on a cloud model |
| `pdf_receipt.kedi` | read a receipt from a PDF, or from an image of its page |
| `documents.py` | send each model a PDF or a rendered page, and score the answers |
| `make_pdfs.py` | write the receipts as PDFs with a text layer |
| `make_receipts.py` | draw the receipts and the ground truth |
| `receipts/` | the images, the PDFs and `truth.json` |
| `requirements.txt` | `cactus-compute`, pinned, for Mirage |
