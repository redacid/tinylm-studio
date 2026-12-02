# User guide

How to use tinylm-studio, screen by screen, and how to set it up for your network and hardware.
For the HTTP API see [api.md](api.md); for the design and roadmap see the
[implementation plan](implementation-plan.md).

- [Start](#start)
- [Chat](#chat)
- [Models](#models)
  - [Model settings: context, threads, sampling, thinking](#model-settings)
- [Data: collections, files, web search and websites](#data)
  - [Moving a collection to another engine](#moving-a-collection-to-another-engine)
- [SQL: queries over the data](#sql)
- [Datasets](#datasets)
  - [Generating examples from your documents](#generating-examples)
- [Teachers: OpenRouter, Anthropic, subscriptions and local models](#teachers)
- [Training](#training)
  - [Exporting a fine-tuned model to GGUF](#exporting-to-gguf)
  - [Moving a model between a pod and this computer](#moving-a-model)
- [Evaluation](#evaluation)
- [Settings](#settings)
  - [Chat settings](#chat-settings)
  - [Search settings: providers and site filters](#search-settings)
  - [Crawler settings: robots.txt, rate, defaults](#crawler-settings)
  - [Logs: what the engine and the app did](#logs)
  - [Proxy for crawling and search](#proxy)
  - [Crawling through a real browser (CDP)](#browser-cdp)
  - [Web search: SearXNG setup](#web-search)
  - [Hardware: threads and GPU](#hardware)
- [Where data is stored](#where-data-is-stored)
- [Command line](#command-line)
- [Troubleshooting](#troubleshooting)
  - [A gated model does not download (401 / 403)](#a-gated-model-does-not-download)

## Start

```bash
make setup   # once: the engine's Python environment and the desktop app's dependencies
make run     # start the app; it starts the engine and shows "Engine ready" in the top right
```

The window and the taskbar show the app's icon (`desktop/assets/icon.svg`; on macOS in the
Dock), and the same logo stands next to the tinylm-studio name at the left of the window header:

![The window header: logo, tabs and engine status](images/header.png)

On Linux, `make desktop-entry` adds tinylm-studio to the system's application menu: it
writes `~/.local/share/applications/tinylm-studio.desktop`, which starts the app with `make run`
from this folder and groups its window under the icon in the taskbar. Delete that file to remove
the entry; run the target again after moving the repository.

### Installing the app

Instead of running it from the repository, the app can be installed from a package. Each
release has a `.deb` and an `.rpm` on
[GitHub releases](https://github.com/redacid/tinylm-studio/releases); or build one yourself:

```bash
make deb        # Debian, Ubuntu, Mint: desktop/out/tinylm-studio-<version>[-<commit>]-amd64.deb
make rpm        # Fedora, RHEL, openSUSE (needs rpmbuild: apt install rpm)
make appimage   # one file that runs on most distributions without installing
make tarball    # a .tar.gz to unpack anywhere
make package    # all of them; PACKAGES="deb AppImage" picks some
```

```bash
sudo apt install ./desktop/out/tinylm-studio-0.1.0-amd64.deb   # or: sudo dnf install ./…rpm
```

A package built from a release tag (`git checkout 0.1.0`) is named by the tag,
`tinylm-studio-0.1.0-amd64.deb`; one built from a branch also names the commit,
`tinylm-studio-0.1.0-5a0d901-amd64.deb` (see [releasing.md](releasing.md#what-builds-are-named-by)).

The installed app is in the system menu with its icon and starts from there (or as
`tinylm-studio`). It needs Python 3.11+ on the computer (the deb and rpm depend on it); on its
first start it installs the engine into its own environment,
`~/.local/share/tinylm-studio/app-venv`, which takes a few minutes and downloads PyTorch and the
other packages, and again after an update. `uv` makes that faster if it is installed. The app
keeps its settings where `make run` keeps them, so both see the same engine settings, RunPod pod
and chat settings, and the models and collections in the engine's data folder.

An installed app does not read the repository's `.env`: settings such as `TINYLM_PYTHON` or
`TINYLM_TORCH` (the PyTorch build to install, see `scripts/setup-engine.sh`) come from the
environment it is started in, e.g. `~/.profile`. The Hugging Face token, the proxy and the other
[engine options](#engine-options) can be set in the app itself instead.

After pulling changes that add Python packages (see `engine/pyproject.toml`), run
`make setup-engine` again: the app installs the engine only on its very first start.

Settings go into `.env` in the repository (`cp .env.example .env`); every `make` target and the
app read it.

Switching tabs stops nothing. Crawls, example generation, training, evaluation and exports run
in the engine; each tab keeps its form, selection and progress while another one is shown, and
refreshes its lists when you come back. Closing the app stops the engine, and with it a run in
progress.

Anything that takes more than a moment shows a spinning icon with what is going on: loading
collections, documents, datasets, examples, models and runs (slow with an engine on a pod or a
server), adding files, importing and exporting a collection or a dataset, installing an
imported model. The buttons that would start another such operation wait until it is done.

The app follows the system's light or dark theme. Colors carry meaning across the tabs: blue for
section titles, table headers, the selected item and the main button of a form; green for the
assistant's answers and finished runs; red for errors and for the button that confirms a delete.

Tabs, buttons, run states, the engine status and log levels have icons, colored by what they do:
green adds or starts (Add, Crawl, Start), red deletes or stops (Delete, Stop, Terminate), blue
saves or looks up (Save, Search, Refresh), teal moves data in or out (Import, Export, Download),
purple edits or makes something new (Edit, Generate, Create pod) and amber undoes (Discard
changes, Reset to defaults). A filled button shows its icon in white. A running job's badge has a
spinning icon, a finished one a check, a failed one an exclamation mark. The icons come from the
[Tabler Icons](https://tabler.io/icons) font, which is bundled with the app, so they also show
without a network.

The window has no menu bar: everything is on the tabs. F12 or Ctrl+Shift+I opens the developer
tools, for a look at what the app does.

## Chat

![Chat with answers from a collection](images/chat.png)

- Pick a **model** in the first list. Downloaded models, fine-tuned models and (with
  `TINYLM_ENABLE_ECHO=true`) the test model `echo` are offered.
- Saved [teachers](#teachers) are offered too, under **Teachers (API)**: talk to the large model
  on OpenRouter, Claude or another API that writes your examples or judges your models, with or
  without your data, for example to see how it answers a question before generating examples.
  It answers through its API, as it is written, and the model loaded on the engine stays
  loaded. Model settings from the Models screen do not apply to it. An error from the API (a
  wrong key, a rate limit) is shown as the answer.
- Pick **Data: \<collection\>** to answer from your uploaded data. The answer lists the sources
  it was given; the model is asked to cite them as [1], [2]. A source from a website opens its
  page in the browser (the site is shown after the name); a file added with `make ingest` is
  shown in the file manager. Files uploaded in the app keep only their name, so they are not
  links. Hover a source to see its address and the text the answer got from it.
- The **system prompt** sets the assistant's role or tone for the conversation. It starts with
  the default one from [Chat settings](#chat-settings).
- The line under each answer shows where the time went: loading the model, searching the data,
  reading the prompt (tokens per second) and writing the answer. Use it to see what is slow.
- **New chat** clears the conversation; **Stop** ends an answer early.
- The conversation, the unsent text and the chosen model, data and system prompt stay when you
  switch to another tab, and an answer being written keeps going. Coming back, the chat picks
  up models and collections added on the other tabs. The conversation and the chosen model and
  data are also kept after the app is closed; both can be turned off in
  [Chat settings](#chat-settings).
- The **{ }** button in the corner of each message shows the JSON of that exchange with the
  engine. On a question it opens **Sent**: the request body sent to `/v1/chat/completions`, and
  the request as the model got it, with the system prompt and the sources found in the data.
  On an answer it opens **Received**: the HTTP status and every streamed chunk, including
  `sources` and `timings` (with streaming off, the one response). **Copy** copies what is shown;
  Esc closes it.

![The JSON sent for a question](images/chat-trace.png)

The same models answer through the OpenAI- and Anthropic-compatible APIs, so any client or SDK
can use them (see [api.md](api.md)).

## Models

![Models: installed models and a download from Hugging Face](images/models.png)

- **Installed models** lists every model in `<data dir>/models/`: its format, size on disk and
  the Hugging Face repo (and file) it came from; **loaded** marks the one in memory. Any GGUF
  file or Hugging Face model folder copied into `<data dir>/models/<name>/` appears too.
- **Delete** removes the model's folder and its settings. Deleting a base model that fine-tuned
  models need warns first: they stop working until it is downloaded again.
- **Settings** opens the model's own settings (see below); the ones changed from the defaults
  are listed under its name.
- **Find models on Hugging Face** searches all open models, most downloaded first. Pick
  **GGUF** for fast answers through llama.cpp, or **PyTorch** for models that can be fine-tuned.
  **Choose** lists a GGUF repo's files: one per quantization (Q4_K_M is a good balance, Q8_0 is
  close to the original, smaller ones lose quality) with its size; **Download** gets that one
  file (all parts of a split one). For PyTorch, **Download** gets the weights, config and
  tokenizer. The model is saved under the file or repo name, e.g. `gemma-3-4b-it-q4_k_m`, and
  the progress shows above the search.
- **Recommended models** are the tested ones, downloaded with one click. GGUF models (`-gguf`)
  run through llama.cpp and are the fast choice for chatting on a CPU; the default is
  `gemma-3-4b-gguf`. Models with PyTorch weights (e.g. `qwen3-0.6b`) are slower to chat with but
  are the ones that can be fine-tuned.
- Gemma and Llama models are gated: accept their license on Hugging Face and paste your token
  under Settings › [Engine options](#engine-options) (or put it into `.env` as `HF_TOKEN=...`
  and start the app with `make run`). A token also makes downloads faster. If the token is
  missing, the gated models are marked in red.
- Every model has its own license, shown on its Hugging Face page, and it also applies to the
  models you fine-tune from it: Qwen3 and SmolLM2 are Apache-2.0, while Llama and Gemma come with
  terms that restrict use and redistribution. Check it before sharing or selling a fine-tuned
  model; see [License](../README.md#license).
- If a gated model does not download, see
  [Troubleshooting](#a-gated-model-does-not-download).
- **Fine-tuned models** show the base model, the dataset and the final loss. Deleting one
  removes its folder; the base model stays. **Export to GGUF** turns one into a fast llama.cpp
  model, see [Exporting to GGUF](#exporting-to-gguf).

![Searching Hugging Face and choosing a GGUF file](images/models-search.png)

### Model settings

![The settings of one model](images/model-settings.png)

Each model keeps its own settings; an empty field uses the default shown in it.

| Setting | Default | What it does |
|---|---|---|
| Context size | 4096 | GGUF only. Tokens the model sees at once: prompt, sources and answer. More takes more memory. |
| GPU layers | -1 (all) | GGUF only. Layers put on the GPU when llama.cpp was built with GPU support; 0 is CPU only. |
| Batch size | 512 | GGUF only. Prompt tokens read in one step; larger reads long prompts faster. |
| CPU threads | engine's ([Engine options](#engine-options)) | Threads for this model. |
| Max answer length | 512 | Tokens an answer may take. |
| Temperature | 0.7 | 0 always picks the most likely word; higher is more varied. |
| Top P | 1 | Picks only from the most likely words that make up this share. |
| Top K | runtime's (40 in llama.cpp) | Picks only from this many most likely words; 0 turns it off. |
| Min P | runtime's (0.05 in llama.cpp) | Drops words less likely than this share of the most likely one. |
| Repetition penalty | engine's, 1.1 ([Engine options](#engine-options)) | Above 1 makes repeating words less likely. |
| Thinking | off | Lets models with a reasoning mode (Qwen3) think before they answer: better, but slower. |
| Collection | none | Optional. Requests that name no data answer from this collection, with sources. |
| Sources per answer | engine's, 4 ([Engine options](#engine-options)) | How many pieces of the collection an answer gets. |

The first four are used when the model is loaded, so saving a change to them unloads it and the
next request loads it again. The answer settings apply at once, to every request that does not
set them itself: API clients that leave them out, and the chat for the fields left empty in
[Chat settings](#chat-settings). The settings are kept by the engine in
`<data dir>/models/.model-settings.json`.

**A model with its own collection.** A collection can't be put into the model's weights
reliably: fine-tuning a small model on facts teaches it the training answers, but on new
questions it still invents (compare the training and held-out loss of a fine-tuned model).
Instead, a model can be given a collection: in the chat, picking the model selects its
collection (it can still be changed, or set to **No data**), and API requests to it that name
no `collection` answer from it. An exported model can take the collection along, see
[Exporting to GGUF](#exporting-to-gguf), and **With sources in the prompt** on the generation
form teaches a model to answer from the sources it is given.

- **Teachers** at the bottom of the screen are the models that write training examples; see
  [Teachers](#teachers).

## Data

![Data: a collection with files, web search and a saved website](images/data.png)

A **collection** is a set of documents that chat can answer from. Create one on the left, then:

- **Add files** or **Add folder**: PDF, DOCX, PPTX, XLSX, CSV, HTML, Markdown, text and JSON.
  The same content added twice is stored once.
- **Find on the web** (needs a [search provider](#web-search)): search for pages or videos,
  tick results and add them.

  ![Web search results with what happened to each page](images/search.png)

  - **Pages** are downloaded and indexed; each result shows whether it was added, was already
    there, was skipped (too little text, or not allowed by robots.txt) or could not be
    downloaded.
  - **Save as websites** keeps the sites of the ticked pages for crawling them further.
  - **Videos** (trailers, walkthroughs) are kept as links with their title and description, so
    answers can point to them.
- **Websites**: save a site once and crawl it again whenever you like.

  ![Adding a website](images/website-form.png)

  - *Pages* is the number of **new** pages to download per run. Pages downloaded before are
    walked through without downloading them again and are not counted, so every run continues
    where the last one stopped until the whole site is in the collection.
  - *Depth* is how many links away from the start addresses to go.
  - The crawl never leaves the start sites: links to other sites, and to other subdomains of
    the same site (`auction.example.com` from `example.com`), are not followed.
    *Only under these addresses* keeps it to the start addresses' folders as well: from
    `https://example.com/guides/` it follows `/guides/…` links but not the rest of the site.
    The folder is the address up to its last `/`, so `https://example.com/guides` (no slash at
    the end) means the whole site.
  - Redirects are followed, HTTP ones and `<meta http-equiv="refresh">` pages. A start address
    that redirects (`http://` to `https://`, `example.com` to `www.example.com` or a new
    domain, `/` to `/uk/`) is crawled where it leads: that site and folder count as the start.
    Where any other page redirects is checked like a link before anything is downloaded from
    there: another site, a folder outside *Only under these addresses*, a skipped file type
    or an address matching *Skip links matching* is skipped. So `*.pdf` also skips
    `/filer/canonical/1785745704/3279/` when it redirects to a `.pdf` file.
  - *Skip links matching* lists links this website never follows, one per line: tags, sorting,
    login pages, a forum. A part of the address (`/tag/`, `?sort=`, `/login`) matches anywhere
    in it; a pattern with `*` covers the whole address (`*/forum/*`, `*.pdf`). Only `*` is
    special, and letter case is ignored. The start addresses are always fetched.
  - *Per minute* limits requests to each site. Keep it low (the default is 20) so the site is
    not overloaded and does not ban you.
  - *Browser (CDP)* loads pages in a real Chrome or Chromium, for sites that need JavaScript or
    block simple clients (see [Browser (CDP)](#browser-cdp)).
  - robots.txt is followed unless it is turned off in
    [Crawler settings](#crawler-settings), and a site that answers "too many requests" is paused
    for as long as it asks.
  - A new website starts with the pages, depth and requests per minute from Crawler settings.

  ![A finished crawl](images/websites.png)

- **Documents**: everything in the collection, 50 per page, with search by name or address,
  a filter for uploaded files or web pages, and sorting.

  ![Documents of a collection](images/documents.png)

### Moving a collection to another engine

To use a collection on another engine (a [RunPod pod](#engine), a server) without crawling or
uploading it again:

1. On the engine that has it (usually this computer's), select the collection and click
   **Export**: it is saved as `<name>.tinylm.jsonl`, its documents already split into chunks and
   indexed.
2. Switch to the other engine in Settings › Engine, open **Data** and click
   **Import collection** with that file. The collection of the same name is made if missing and
   the documents are copied in as they are, in seconds; documents it already has are skipped, so
   importing again only adds what is new. Only if the two engines use different embedding models
   (`TINYLM_EMBEDDING_MODEL`) are the documents indexed again with the other engine's model,
   which takes longer.

![A collection imported into a remote engine](images/data-import.png)

The saved websites of a collection are not exported, only its documents.

## SQL

![SQL: the tables with their fields, examples and a query's result](images/sql.png)

The **SQL** tab runs SQL queries (SQLite) over the data: collections, documents, their chunks
and the full-text index, saved websites and crawled pages. On the left are the tables with
their fields, types and what each field holds (click a table to open it; click a name to put it
in the query), and example queries: click one to load it.

- **Run** (or Ctrl+Enter) runs the query and shows up to **Rows at most** rows (500 by default,
  up to 10,000); when there are more, the line under the query says so. The query stays there
  after a restart.
- A query is one `SELECT` (or `WITH`) over the listed tables, or a `DELETE FROM` a table
  marked **delete** (collections, documents, chunks, websites, crawled pages), for example
  `DELETE FROM documents WHERE source LIKE '%https://example.com/old/%'`. A `DELETE` first
  shows how many rows match; **Delete** removes them, the way the Data tab does: a document
  takes its chunks, search index entries and crawled page along, a collection all of its
  documents and websites. It cannot be undone.

  ![SQL: a DELETE waiting to be confirmed](images/sql-delete.png)

- Other changes (`INSERT`, `UPDATE`, `DROP`), `PRAGMA`, `ATTACH`, other tables (such as the
  teachers with their API keys) and several statements at once are refused, and a query is
  stopped after 15 seconds.
- Full-text search: `chunk_text MATCH 'words'` finds chunks by word (`rowid` is `chunks.id`),
  `bm25(chunk_text)` ranks them and `snippet(chunk_text, 0, '[', ']', '…', 12)` shows where
  the words are.
- SQLite's `lower()` and `LIKE` ignore case only for Latin letters; `casefold(text)` works for
  Cyrillic too: `WHERE casefold(c.text) LIKE '%' || casefold('Відьмак') || '%'`.

## Datasets

![Datasets: imported examples](images/datasets.png)

A dataset holds examples of conversations: questions and the answers the model should learn to
give. Fine-tuning teaches a model the **style and format** of these answers (tone, structure,
language); facts are better left to collections and chat with data.

- **Import file**: JSONL, JSON or CSV. Each record is either a chat
  (`{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`)
  or a pair (`prompt`/`completion`, `question`/`answer`, `instruction`/`input`/`output`), with an
  optional `system`. Bad records are skipped and listed with their line numbers.
  [examples/game-hints.jsonl](examples/game-hints.jsonl) is a small sample in Ukrainian, Russian
  and English.
- **Export** saves the examples to `<name>.jsonl` in the chat format above. **Import file** with
  it on another engine (a RunPod pod, say) moves the dataset there; examples keep their origin
  (and the document a generated one was written from), and ones already there are skipped.
- **Add example**, **Edit** and **Delete** change examples by hand.
- **Evaluation %** holds examples out of training to measure the model on data it has not
  seen. Each example stays in its part when others are added or removed.
- Each example shows where it came from: **imported**, **generated** (with the document it was
  written from) or written by hand. The origin filter shows one kind at a time, for example to
  review generated examples before training.
- Each example also shows when it was added. The list is sorted newest first; the sort menu
  also offers oldest first, longest first and shortest first (by the length of the
  conversation), for example to find the longest examples before training with a short
  `max_length`.

### Generating examples

Writing hundreds of examples by hand is slow. **Generate** lets a larger *teacher* model write
them from the documents of a collection: it reads a chunk of text, writes question and answer
pairs that use only facts from that text, and then checks them.

![Generating examples from a collection](images/generate.png)

1. Add documents, websites or search results to a collection on the **Data** screen.
2. Add a teacher on the **Models** screen ([Teachers](#teachers)), or install a model to use as
   a local teacher.
3. Open the dataset, press **Generate**, pick the collection and the teacher, and press
   **Generate** in the panel.

Settings:

- **Chunks**: how many pieces of text the teacher reads in this run (about 1,000 characters
  each). Every run continues with chunks this dataset has not used yet, so you can generate in
  small portions and review in between. Chunks shorter than 300 characters are skipped.
- **Pairs per chunk**: question and answer pairs written from each chunk (3 by default).
- **Languages**: Ukrainian, Russian and/or English. With several, the pairs are spread over
  them; with none, each pair is in the language of its text. Pairs in another language are
  dropped.
- **Answer style**: how answers should look, e.g. "a one-line tip, then numbered steps". The
  examples you wrote or imported into the dataset are also shown to the teacher as samples of the
  style, so a few good hand-written examples go a long way.
- **System prompt of the examples**: added as the system message of every generated example.
  Use the same one later in chat.
- **Add a question the text does not answer**: one more pair per chunk where the answer honestly
  says there is no such information. This teaches the small model not to invent facts.
- **Check pairs against the text**: a second request per chunk in which the teacher drops pairs
  the text does not support. It doubles the number of requests but catches made-up answers.
  When the check reply is not JSON, the pairs are kept unchecked and the request shows the start
  of the reply.
- **With sources in the prompt** (off by default): each example is written the way the chat asks
  a model with data. Its system prompt gets four sources found in the collection for the
  question, among them the text the pair was written from, and the answer ends with that
  source's number, like `[2]`. A model trained on them learns to answer from the sources it is
  given and to cite them; use it for a model that will answer with a collection.

The progress shows chunks read, pairs written and added, duplicates, and why pairs were dropped
(wrong language, too short or long, not supported by the text). Below it, every request to
the teacher is listed, newest first (the last 10; **Show all** for the rest): the time, the
document, whether it wrote the pairs or checked them, the **model** and **provider** that
answered, and the result (pairs written, pairs supported by the text and how many of them
were added) or, in red, the error.
Model and provider are what the API reports: OpenRouter can route a request to another model
than the one asked for (`openrouter/auto`, fallbacks) and to one of several upstream providers,
and names the provider in its errors too; when an answer names none, the model asked for is
shown. **Stop** ends the run after the
current chunk; what was added stays. When a free provider's rate limit is reached, the run waits
and retries by itself. After three failed chunks in a row (for example, a wrong API key) the run
stops with the reason.

![Generated examples with the document they were written from](images/generated.png)

Always skim generated examples before training: delete wrong ones and fix the style where
needed. Generated examples are marked, so they are easy to find with the origin filter.

## Teachers

A teacher is the model that writes examples. Teachers are set up at the bottom of the
**Models** screen.

![Adding OpenRouter as a teacher](images/teacher-form.png)

- **OpenRouter** gives access to many models through one key, including free ones (their ids
  end with `:free`). Create a key at [openrouter.ai/keys](https://openrouter.ai/keys), press
  **Add teacher**, keep the OpenRouter provider, paste the key, press **List models** and pick a
  model; **Free only** hides the paid ones. Free models are limited to about 20 requests per
  minute (and a daily limit), so the requests-per-minute field is preset to 20.
- **Any OpenAI-compatible API**: OpenAI, Groq, or a server on your computer such as Ollama
  (`http://localhost:11434/v1`) or LM Studio (`http://localhost:1234/v1`). Choose a preset or
  **Other** and enter the base URL; servers on your computer need no key.
- **Anthropic** (Claude): choose the Anthropic provider and paste a key from
  [console.anthropic.com](https://console.anthropic.com). Newer Claude models (Haiku 5.5,
  Sonnet 5.5, Opus 4.7 and later) refuse a temperature; the studio then asks them without one.
- **A subscription** (Claude Pro or Max, ChatGPT, a Google account) instead of API keys: see
  [Subscriptions through a command-line tool](#subscriptions-through-a-command-line-tool) below.
- **Installed models** are offered as teachers without any setup. They are free and private,
  but a 4B model on a CPU takes minutes per chunk; use them for small runs.

Each teacher needs its own name (it defaults to the model); the chat and the API know it as
`tinylm/teacher/<name>`. Teachers saved with the same name by an older version keep working
for generation, but the chat answers with the oldest of them, and the engine log warns about
them; rename the others.

**Test** sends a tiny request and shows the answer, with the model and provider that answered,
or the provider's error. **Requests per
minute** keeps the studio under the provider's limit; leave it empty for no limit.

The answer settings apply to everything the teacher does: the chat, generating examples and
judging. Left empty, each request uses its own (512 tokens in the chat, more for generating
and judging).
- **Max tokens**: the length of an answer. Models that think count their thinking toward it,
  so a thinking model with a small limit can use it all up before answering; the chat then
  says so. Give such a model a few thousand, or turn its thinking off.
- **Temperature**: how varied the answers are.
- **Thinking**: *The model's default*, *Off* or *On*, for models that think before answering
  (Claude 4.6 and later, OpenRouter's reasoning models). Some models cannot turn it off.

### Subscriptions through a command-line tool

A teacher can answer with a subscription instead of an API key, through the subscription's own
command-line tool: **Claude Code** (`claude`, a Claude Pro or Max plan), **Codex CLI**
(`codex`, a ChatGPT plan) or **Gemini CLI** (`gemini`, a Google account). The engine runs the
tool headless for every request, in an empty folder and without its tools (it cannot read
files or run commands), and reads the answer. The login is the engine's own: you log each tool
in once under **Settings › Subscriptions**, and the engine keeps it in its data folder.

![A Claude subscription as a teacher](images/teacher-cli.png)

1. Install the tool on the computer the engine runs on (the engine's container image has all
   three), and log it in under [Settings › Subscriptions](#subscriptions).
2. Press **Add teacher** and choose *Claude subscription (Claude Code)*, *ChatGPT subscription
   (Codex CLI)* or *Google account (Gemini CLI)*. **Program** is the command, or its full path
   when the engine does not find it on its `PATH`.
3. **Model** is optional: empty leaves it to the tool. **List models** offers Claude Code's
   `sonnet`, `opus` and `haiku`, the models of Codex CLI's catalog (`codex debug models`, the
   account's once it is logged in) and Gemini CLI's `auto`, `pro`, `flash` and `flash-lite`;
   each tool also takes a full model id.
4. Press **Test**. A tool that is not logged in says so; log it in and test again.

Things to know:
- It works where the tool is installed: on this computer, or in the engine's container image,
  which has all three. A container or a RunPod pod keeps the logins on its volume.
- Answers count toward the subscription's usage limits. When a limit is reached the studio
  waits ten minutes and tries again, up to five times, then stops the run; a long generation
  can outlast a limit window.
- Each request starts the tool anew, which adds a second or more per request. The chat streams
  Claude Code's answer as it is written; Codex and Gemini answer at once.
- Max tokens, temperature and thinking are the tool's own and cannot be set. Codex and Gemini
  keep their own system prompt, so the studio's instructions go before the request.
- API keys in the engine's environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `GEMINI_API_KEY` and the like) are not passed to the tool, so it answers with the
  subscription rather than billing the API.
- Check your provider's terms before generating training data with a subscription: they may
  not allow its answers to be used to train other models.

![Saved teachers](images/teachers.png)

API keys are stored in `knowledge.db` on this computer, are sent only to the teacher's base URL,
and are never shown again: when you edit a teacher, leave the key empty to keep the saved one.
Generating sends the text of your documents to the provider, so prefer a local teacher for
private data.

## Training

![Training: a finished run and its loss](images/training.png)

1. Download a base model with PyTorch weights on the Models tab, such as `qwen3-0.6b`.
2. Name the new model, pick the base model and the dataset, and press **Start training**.
3. Follow the loss. The training loss (line) and the held-out loss (dots) should both go down;
   if the held-out loss starts going up while the training loss keeps falling, the model is
   memorizing the examples: use fewer epochs.
4. When the run finishes, the new model is in the chat's model list and in the APIs.

Settings:

| Setting | Default | What it does |
|---|---|---|
| Epochs | 3 | Passes over the training examples |
| Learning rate | 0.0002 | How fast the adapter changes; too high makes the loss jump |
| LoRA rank | 16 | Size of the adapter: higher learns more, trains slower |
| Max tokens | 1024 | Longer examples are cut; shorter is faster and needs less memory |
| Batch × Accumulate | 1 × 4 | Examples per step; the default keeps a 0.6B model at about 6 GB of RAM |
| Device | Auto | An NVIDIA GPU when PyTorch sees one, otherwise the CPU (all physical cores) |

Training runs in its own process, one run at a time. **Stop** saves a checkpoint;
**Resume** continues from it, also after the app was closed in the middle of a run. On a CPU,
LoRA on a 0.6B model takes on the order of 15 seconds per step on 4 cores (less on more
cores), so 1,000 examples × 3 epochs take hours, not days.

### Exporting to GGUF

A fine-tuned model is a small LoRA adapter on top of its base model and answers through PyTorch,
which is several times slower on a CPU than the GGUF models. **Export to GGUF** on the Models
screen merges the adapter into the base model's weights and writes one GGUF file that llama.cpp
runs, as fast as any other GGUF model of that size. The result is a new model in the list
(e.g. `game-hints-0.6b-q8_0`) that does not need its base model any more.

![Exporting a fine-tuned model](images/export-form.png)

Pick the quantization and, optionally, a name and a collection to take along (**With data**).
With a collection, the new model folder also holds `collection.jsonl` (its documents, split
into pieces) and the model answers from it by default. Copied with the folder to another
machine, the engine there creates the collection when it starts (if there is none of that
name) and indexes it with its own embedding model.

| Quantization | Size of a 0.6B model | Quality |
|---|---|---|
| **Q8_0** (default) | ~0.6 GB | Practically the same as the original |
| **Q4_K_M** | ~0.4 GB | Smaller and faster, a small loss; good for 1.7B and larger |
| **F16** | ~1.2 GB | The original weights, the largest |

The export runs in the background in its own process: getting the converter, merging, converting
and quantizing. It takes a minute or two for a 0.6B model and needs about twice the model's size
in free memory and disk while it runs.

![The exported model on the Models screen](images/models-trained.png)

- The converter is llama.cpp's own `convert_hf_to_gguf.py`, taken from the source package of the
  installed llama-cpp-python, so the file matches the llama.cpp that runs it. The first export
  downloads it from PyPI (about 75 MB, of which 2 MB are kept in `<data dir>/tools/`). Offline,
  point **llama.cpp folder** in [Engine options](#engine-options) (or `TINYLM_LLAMA_CPP_DIR`)
  to a llama.cpp checkout instead.
- Compare the exported model with the adapter on the [Evaluation](#evaluation) screen: Q8_0
  should score the same; Q4_K_M a little lower.
- If the base model's tokenizer is unknown to llama.cpp, the export still finishes and says so;
  the catalog's base models are all known.
- A failed export names the error and the step it happened in; for an error without a message,
  such as a failed check in llama.cpp's converter, it shows the line of code that failed. The
  whole log is in `<data dir>/workspace/exports/<id>/worker.log`.
- Gemma 3 models are converted with the base model's SentencePiece `tokenizer.model`, which the
  export copies next to the merged model.
- "Export failed: ModuleNotFoundError while ..." means the engine's environment is older than the
  code; see [An export fails with ModuleNotFoundError](#an-export-fails-with-modulenotfounderror).

### Moving a model

Train on a [RunPod pod](#engine) with a GPU, then use the model on this computer, or the other
way round: take a model you have here to a pod.

![Saving a fine-tuned model from a pod](images/models-transfer.png)

1. Connected to the engine that has the model (the pod), click **Save to file** next to it on
   the Models screen and pick where to save `<model>.tar`: the model's folder and its settings.
2. Switch to the other engine in Settings › Engine, open **Models** and click **Import model**
   with that file. It is uploaded in parts and installed under the same name; a model of that
   name must not be installed there yet.

**Import model** also takes a `.gguf` file, which becomes a model named after the file.

- A fine-tuned model (a LoRA adapter) is small, tens of MB, but answers only where its base
  model is installed too: download the base model there from the catalog, or move it the same
  way. A GGUF export of it does not need the base model and runs much faster on a CPU, so
  exporting on the pod before saving is usually the better choice.
- The model's settings come along; a collection it answers from comes along only inside a GGUF
  export made **With data** (otherwise move the collection with
  [Export and Import collection](#moving-a-collection-to-another-engine)).
- Saving and uploading go straight between the engine and the file, so models of many GB do not
  fill the app's memory; the progress shows on the Models screen.

## Evaluation

![Comparing the base model with the fine-tuned one](images/evaluation.png)

Evaluation shows whether fine-tuning helped: every chosen model answers the held-out questions
of a dataset (the examples kept out of training by **Evaluation %**), and the answers are
compared with the dataset's own answers.

![Starting an evaluation](images/evaluation-form.png)

1. Open **Evaluation** → **New evaluation** and pick a dataset. The fine-tuned models of that
   dataset and their base models are selected already; add others to compare (up to four).
2. Optionally pick a **judge**: a teacher from the Models screen ([Teachers](#teachers)) or an
   installed model. Without one, answers are scored by similarity only. An installed judge runs
   on the same engine after all answers are written, so it costs nothing but time; pick one
   clearly larger than the models it scores (on a GPU pod, a model of 7B or more), since a
   small model scores no better than it answers. Reasoning models get room to think before
   their verdict.
3. **Examples** limits how many held-out questions are used; **Max answer tokens** caps each
   answer. Press **Start evaluation**.

The report has one row per model:

- **Judge score**, 1 to 5: the judge reads the question, the expected answer and every model's
  answer and scores each one (5 is as good as the expected answer, 1 is wrong or invented). The
  answers are shown to it under shuffled letters, so it does not know which model wrote what.
- **Similarity**, 0 to 100 (chrF): how much of the expected answer's text the answer repeats,
  by character sequences, so Ukrainian and Russian word forms still count. It needs no judge
  but rewards wording, not correctness: an answer in the right format with a wrong number still
  scores high. Use it to see that a model picked up the style; trust the judge for content.
- **Seconds per answer** and **answer length**.

Below, every question shows the expected answer and each model's answer with its scores and the
judge's reason, so you can see *what* changed. Models answer one after another on this
computer, the judge after all answers are written. **Stop** keeps the report of what was done;
reports are kept until you delete them.

## Settings

The **Settings** tab holds the app's own settings, saved as you change them and kept after a
restart, except the engine options, the search and crawler settings and the subscriptions'
logins, which the engine keeps. Only where the engine keeps its data, its address, its API key and
how it is installed stay in `.env`; see [below](#engine-settings-env).

### Engine

Where the engine runs, shown in the window header (**Engine ready · v0.1.0 (5a0d901) · port
42153**: the engine's version, the git commit it was built from, and the port, host or RunPod
pod):

- **On this computer** (default): the app starts the engine itself on a free port and stops it
  when it closes.
- **Remote engine**: an engine started elsewhere, e.g. the [container image](deployment.md#container-image)
  on a server or in a cluster. Enter its address (`https://engine.example:8765`) and its
  `TINYLM_API_KEY`, then **Connect**. A wrong key shows **The engine refused the API key**.
- **RunPod**: a GPU pod on [runpod.io](https://www.runpod.io/) running the engine's `cuda` image,
  or a CPU pod running the `cpu` image, which the app creates, starts and stops (see [RunPod](deployment.md#runpod) for building and
  pushing the image).

![A remote engine](images/engine-remote.png)

While the app is connected, **Connected engine** shows the engine's address and the API key the
app sends with every request, so that other tools (curl, scripts, an OpenAI or Anthropic client)
can use the same engine. The key is hidden until you click **Show**; **Copy** puts the address or
the key on the clipboard. For **On this computer** the key is the `TINYLM_API_KEY` of the
environment the app was started in (`.env`, which `make run` exports); without one the field
says **None** and the engine answers without a key. Send it as `Authorization: Bearer <key>` or
`x-api-key: <key>`.

![The connected engine's address and API key](images/engine-local.png)

Each engine has its own models, collections, datasets and training runs: switching shows the
other engine's, nothing is copied. The chat settings below stay with the app.

For **RunPod**, enter your RunPod API key (console > Credentials > API Keys, with **All**
permissions) and the image `make image-push` printed, e.g.
`docker.io/<you>/tinylm-engine:0.1.0-5a0d901-cuda` (engine version, commit, variant). With the
key set, the app loads RunPod's lists of GPUs, CPUs, data centers and your network volumes, with
prices and what is free now (**Refresh lists** loads them again; a typed new key is saved first):

| Field | Default | Meaning |
|---|---|---|
| Name | `tinylm-engine` | The pod's name on runpod.io |
| Pod type | GPU | **GPU** (the `cuda` image): answers and fine-tuning on the GPU. **CPU only** (the `cpu` image): cheaper, for answers with small GGUF models |
| Cloud | Secure | **Secure** (RunPod's data centers) or **Community** (cheaper, other people's machines); CPU pods are Secure only. Prices in the lists follow it |
| GPU | NVIDIA GeForce RTX 4090 | A table of RunPod's GPUs; click a row to choose. Each shows its maker (NVIDIA, AMD), video memory, price per hour (green: the cheapest one free now) and how many are free now (many, some, few, none, colored). NVIDIA GPUs come first, then free ones, then cheaper ones. Only GPUs on hosts with CUDA 12.6 or newer, which the image needs; AMD GPUs are shown greyed out, as the image runs on NVIDIA (CUDA) only. Hovering a column title or a value shows what it means |
| CPU, vCPUs | none, 8 | For a CPU pod: the CPU type with its price per vCPU, and the number of vCPUs (memory grows with it) |
| Network volume | none | One of your network volumes, to keep the data on; it outlives the pod and sets the data center |
| Data center | Any | Where the chosen GPU or CPU is free now; **Any** lets RunPod choose |
| Pod volume, GB | 50 | GPU pods without a network volume: the pod's own volume on `/workspace`, kept while it is stopped, deleted with it |
| Container disk, GB | 30 | The image and temporary files; emptied when the pod stops. A CPU pod without a network volume keeps its data here, so it is lost when the pod stops |

**Free now** is RunPod's own availability level (`availability` in its catalog), not a count:
**many free** (`HIGH`) means a pod should be created at once, **some free** (`MEDIUM`) that
there are some, **few free** (`LOW`) that creating one can fail if others take them first, and
**none free** (`NONE`) that it cannot be created now. It is for the chosen cloud and one GPU; the
data center list shows the same levels per data center.

Under the fields the app shows what the pod costs per hour while it runs, and warns when the
chosen GPU or CPU is not free anywhere, or not in the chosen data center.

![Creating a RunPod pod](images/engine-runpod-create.png)

![A CPU pod on a network volume](images/engine-runpod-cpu.png)

**Show request** shows the request **Create pod** would send to RunPod for the settings in the
form (`POST /v2/pods` and its JSON body), and follows the form as it changes. The engine key is
made only when the pod is created, and the Hugging Face token is not shown:

![The request Create pod sends](images/engine-runpod-request.png)

**Create pod** creates it with a new engine API key (and the `HF_TOKEN` from `.env`, for gated
models; a token pasted in [Engine options](#engine-options) stays with the engine it was saved
in, so paste it again there once the app is connected to the pod), waits until it runs (the first start pulls the image, which takes a few minutes) and
connects; the header shows **Pod provisioning…** until then. The pod's card shows its state, GPU or CPU,
data center, price per hour, uptime and address:

![The engine in a RunPod pod](images/engine-runpod.png)

- **Stop** stops the pod: it is no longer billed, except for its volume, and the app has no
  engine until **Start**. The next app start starts a stopped pod again.
- **Terminate** deletes the pod and its pod volume, after asking; a network volume stays. A pod
  deleted on runpod.io is forgotten by the app too, and the form offers to create a new one.
- **Stop the pod when the app closes** (on by default) stops it on quit, also when the app was
  switched to another engine in the meantime.
- **Use a pod made on runpod.io**: enter the id of a pod you created yourself from the image
  (with port 8765 exposed over HTTP) and its `TINYLM_API_KEY`.

Keys are never shown again once saved; typing replaces them. They are kept in
`~/.config/tinylm-studio-desktop/engine-connection.json`, readable only by you and encrypted with
the system keyring when there is one.

### Engine options

![Engine options](images/engine-options.png)

The engine's own settings, which otherwise come from `.env`. Like the search and crawler
settings they are kept by the engine the app is connected to (in
`<data dir>/workspace/engine-settings.json`, readable only by its owner), so they apply to a
remote engine or a RunPod pod too, and to `make download`, `make crawl` and the other commands.
A value saved here wins over the variable in the table, which only gives the default; **Use the
default** next to a saved value forgets it. Changes take effect at once, without a restart.

| Setting | Default | What it does |
|---|---|---|
| Access token | `HF_TOKEN` or `TINYLM_HF_TOKEN`, then a `hf auth login` | Hugging Face token for gated models (Gemma, Llama) and faster downloads, also of the embedding model. Pasted once and never shown again: the badge shows its first and last characters and where it comes from (**saved here**, **from HF_TOKEN**, **from hf auth login**). **Remove** forgets the saved one; **Don't use it** makes the engine send no token even when the environment has one. |
| Proxy | `TINYLM_PROXY` | HTTP or SOCKS proxy for crawling and the hosted search providers; see [Proxy](#proxy). Its password is shown as `****`; editing the rest keeps it. Empty: no proxy. |
| CPU threads | `TINYLM_THREADS` (physical cores, at most 8) | Threads for answers and GGUF export. The loaded model is let go, so the next answer loads it with the new value. |
| Repetition penalty | `TINYLM_REPETITION_PENALTY` (1.1) | For models without their own [setting](#model-settings); above 1 keeps small models from looping. |
| Sources from data | `TINYLM_RAG_TOP_K` (4) | Chunks of the chosen data an answer gets when neither the request nor the model sets it. |
| Embedding device | `TINYLM_EMBEDDING_DEVICE` (auto) | Where the embedding model runs: `auto` (an NVIDIA GPU when there is one), `cuda`, `cpu` or `mps`; it is loaded again there on the next search or upload. |
| llama.cpp folder | `TINYLM_LLAMA_CPP_DIR` | A llama.cpp checkout on the engine's computer for [exporting to GGUF](#exporting-to-gguf) offline. Empty: the converter is downloaded from PyPI once. |
| Log level | `TINYLM_LOG_LEVEL` (INFO) | What goes to the engine's console and [log](#logs). |

### Chat settings

![Chat settings](images/settings.png)

| Setting | Default | What it does |
|---|---|---|
| Default system prompt | empty | The system prompt the chat starts with; changing it here replaces the one above the chat. |
| Max answer length | model's, 512 | Tokens an answer may take (16 to 8192). |
| Temperature | model's, 0.7 | 0 always picks the most likely word, so the same question gets the same answer; higher is more varied. |
| Top P | model's, 1 | Picks only from the most likely words that together make up this share; 1 turns it off. |
| Repetition penalty | model's, then engine's 1.1 | Above 1 makes repeated words less likely; raise it (1.2 to 1.3) when a small model loops. |
| Sources from data | engine's, 4 | How many chunks of the chosen data an answer gets. More can answer more, but the prompt is longer and slower. Empty uses the engine's [Engine options](#engine-options). |
| Stop sequences | none | One per line; the answer ends before any of them. |
| Show the answer as it is written | on | Off: the chat asks for one complete response (`"stream": false`) and shows it at once. |
| Show the { } button | on | The button with the JSON sent and received on each message. |
| Start with the model and data chosen last time | on | Otherwise the chat starts with the default model and no data. |
| Keep the conversation after the app is closed | on | The conversation and the system prompt come back on the next start; **New chat** still clears it. |

An empty answer setting uses the chosen model's own [settings](#model-settings) from the Models
tab, then the engine's default. **Reset to defaults** restores the table's defaults. The settings
live in the desktop app's own storage (`~/.config/tinylm-studio-desktop/`), not in `.env`, and
apply to the chat screen only; API clients pass the same values in their requests (see
[api.md](api.md)).

### Search settings

![Search settings](images/search-settings.png)

The search on the Data tab (**Find on the web**) and `make search` use the provider and site
filters chosen here. Unlike the chat settings, they are kept by the engine (in
`<data dir>/workspace/search-settings.json`), so they also apply when the engine runs in a
cluster; the `TINYLM_SEARCH_*` and `TINYLM_*_API_KEY` variables only give the defaults.

| Provider | Key | Videos | Filters sites itself | Options |
|---|---|---|---|---|
| **SearXNG** (default) | no, self-hosted (see [Web search](#web-search)) | yes | no | Address |
| **Brave Search** | [brave.com/search/api](https://brave.com/search/api/) | yes | no | |
| **Tavily** | [app.tavily.com](https://app.tavily.com/) | through YouTube and Vimeo | yes | Depth (advanced costs twice the credits), topic (general, news) |
| **Exa** | [dashboard.exa.ai](https://dashboard.exa.ai/) | through YouTube and Vimeo | yes | Search type (auto, fast, instant) |
| **Perplexity** | [docs.perplexity.ai](https://docs.perplexity.ai/) | through YouTube and Vimeo | up to 20 sites | |
| **Serper** (Google's results) | [serper.dev](https://serper.dev/) | yes | no | Country (`ua`, `us`, ...) |

- **API key**: pasted once and never shown again; the card shows **key set** or **no key**.
  **Remove** deletes it. Keys of other providers stay saved when you switch.
- **Only these sites** (empty: any site) and **Never these sites** (empty: none): one domain
  per line, e.g. `ign.com`; addresses like `https://www.ign.com/games` are reduced to the
  domain, and subdomains count too (`wiki.example` covers `en.wiki.example`).
- Patterns work too: `*` stands for any characters, dots included. `*.ua` (or `.ua`) is every
  site in the .ua zone, `*.com` every .com site, `*.google.*` Google in any country
  (`google.com`, `google.co.uk`, `maps.google.com`), `steam*.com` both `steampowered.com` and
  `steamcommunity.com`. `*` alone is not accepted: leave the list empty for any site.
- SearXNG itself has no per-search site filter (its `hostnames` plugin only removes sites for
  every search, in its own settings), and neither do Brave and Serper. With them the search asks
  for `site:<domain>` results for each listed site (up to 5; `*.ua` becomes `site:.ua`) and
  drops results from other sites in the engine, fetching up to 3 pages when the filter leaves
  too few. Tavily, Exa and Perplexity get the lists in their API (Perplexity also takes `.ua`
  for `*.ua`); the results are checked again anyway. A pattern a provider cannot take, like
  `*.google.*`, is applied by the engine alone: with one in **Only these sites** the provider
  searches everywhere and the engine keeps the matching results.
- **Test search** saves and searches for one word, to check the provider and key. Above the
  results on the Data tab, a line shows the provider, the filters and how many results were
  hidden by them.

### Crawler settings

![Crawler settings](images/crawler-settings.png)

Used when pages and websites are added on the Data tab and by `make crawl`. Like the search
settings, they are kept by the engine (in `<data dir>/workspace/crawl-settings.json`); the
variables in the table only give the defaults. Changes apply to crawls started after saving.

| Setting | Default | Meaning |
|---|---|---|
| robots.txt | Follow (`TINYLM_CRAWL_RESPECT_ROBOTS`) | **Follow**: each site's robots.txt is read first, pages it disallows are skipped and its `Crawl-delay` slows the crawl down. **Ignore**: robots.txt is not read at all, for every crawl. Ignore it only on sites you may crawl anyway, such as your own: sites can ban crawlers that do. |
| Requests per minute | 20 (`TINYLM_CRAWL_PER_MINUTE`) | To each site, 1 to 120, for new websites and for pages added from search results. |
| Pages | 50 (`TINYLM_CRAWL_MAX_PAGES`) | New pages a new website downloads per run. |
| Depth | 2 (`TINYLM_CRAWL_MAX_DEPTH`) | Link hops from the start addresses for a new website. |
| Fetching | Plain HTTP (`TINYLM_CRAWL_USE_BROWSER`) | **Browser (CDP)**: pages added from search results, and new websites, load in the browser at **Browser address**. A saved website uses its own **Browser (CDP)** box. Setting only the address changes nothing: pages go through the browser only when this or the website's box says so. |
| User agent | `tinylm-studio/0.1 (local research crawler)` (`TINYLM_USER_AGENT`) | How the crawler introduces itself; robots.txt rules are read for this name. |
| Browser address (CDP) | `http://127.0.0.1:9222` (`TINYLM_CDP_URL`) | Where the browser for [Browser (CDP)](#browser-cdp) websites listens. |

Pages, depth, requests per minute and fetching are only where a new website starts: each saved website
keeps its own values, changed in its form on the Data tab.

### Subscriptions

Settings › **Subscriptions** logs the command-line tools of
[subscription teachers](#subscriptions-through-a-command-line-tool) in: Claude Code, Codex CLI
and Gemini CLI, on the computer the engine runs on, also a remote engine or a RunPod pod. Each
tool shows its version and whether it is logged in, and as whom when it says.

![Logging the subscriptions' tools in](images/subscriptions.png)

Press **Log in** (a spinner shows until the tool has given its link), then **Open the login page** (or **Copy link** to open it on another
computer) and sign in there:
- **Claude Code** (a Claude Pro or Max plan): the page shows a code; paste it and press
  **Send**.
- **Codex CLI** (a ChatGPT plan): enter the one-time code shown here on the page. The login
  finishes by itself once you confirm it there. First turn on device code login for Codex in
  ChatGPT's settings (Settings › Security, linked from the Codex card): without it the page
  refuses with *Enable device code login for Codex… in ChatGPT security settings*.
- **Gemini CLI** (a Google account): the page shows an authorization code; paste it and press
  **Send**.

The logins are the engine's, in `<data dir>/cli-logins` (`TINYLM_CLI_HOME`), on the volume of a
container or pod; they are not the ones you may have in a terminal on this computer, and another
engine needs its own. **Log out** removes one. **The tool's output** shows what the tool printed,
which helps when a login fails. A login nobody finishes stops after 15 minutes.

### Logs

Settings › **Logs** shows what the engine and the app did, newest last, and follows new entries
as they come (every 2 seconds; untick **Follow** to stop):

![Settings › Logs: the engine's log](images/logs-engine.png)

- **Engine** is the log of the engine the app is connected to, read through its API, so with a
  RunPod pod or a remote engine it is that engine's log. It has the engine's start (version,
  commit, data folder, hardware and GPU), models downloaded and loaded, every answer (model,
  collection, tokens and speed), uploads, collections made and deleted, crawls page by page,
  generations, training, exports, evaluations and imports, Python warnings and every error with
  its traceback. Requests that change something, and every failed one, are listed with their
  status; successful reads are not, as the app checks status every few seconds.
- **App** is this app's own log: starting the engine (and its last output when it exits),
  connecting to a remote engine or a pod, RunPod requests and pod actions, and errors.

Levels have colors and icons (INFO blue, WARN yellow, ERROR red, with the row tinted), so do the parts of
the app (`http`, `chat`, `api.knowledge`, …), request methods and status codes, and numbers with
units. The list can be cut to warnings and errors, or filtered by text (a collection's name,
`crawl`, a model). The files:

- the engine's: `logs/engine.log` in the data folder (`/workspace/tinylm-studio/logs/` in the
  container image), kept to 4 files of 5 MB;
- the app's: `logs/app.log` in the app's settings folder (`~/.config/tinylm-studio-desktop` on
  Linux), kept to 2 files of 5 MB; **Open folder** opens it.

**Log level** in [Engine options](#engine-options) (default: `TINYLM_LOG_LEVEL` in `.env`) sets
how much the engine logs: `DEBUG` (everything, with each successful request), `INFO` (the
default), `WARNING` or `ERROR`; it changes at once. The app's own log shows its RunPod status
checks only with `TINYLM_LOG_LEVEL=DEBUG` in its environment.

![Settings › Logs: the app's log](images/logs-app.png)

### Engine settings (.env)

Put these into `.env` (see [.env.example](../.env.example)); the full list is in
[api.md](api.md#settings). The ones that [Engine options](#engine-options), the search and the
crawler settings can change in the app are only defaults there: a value saved in the app wins.
Only these have no place in the app, because the engine needs them before it starts or they
belong to the computer it runs on: `TINYLM_DATA_DIR`, `TINYLM_HOST` and `TINYLM_PORT`,
`TINYLM_API_KEY`, `TINYLM_CORS_ORIGINS`, `TINYLM_EMBEDDING_MODEL` (the data folder's index is
built with it), `TINYLM_CLI_HOME`, `TINYLM_ENABLE_ECHO`, and how the engine is installed
(`TINYLM_PYTHON`, `TINYLM_VENV`, `TINYLM_TORCH`, `TINYLM_LLAMA`).

### Proxy

**Proxy** in [Engine options](#engine-options), or `TINYLM_PROXY`, sends crawler traffic, and
requests to the hosted search providers (all but SearXNG), through a proxy:

```bash
TINYLM_PROXY=http://user:password@proxy.example:3128
TINYLM_PROXY=socks5://127.0.0.1:1080     # names resolved locally
TINYLM_PROXY=socks5h://127.0.0.1:1080    # names resolved by the proxy (e.g. Tor)
```

Model downloads from Hugging Face use the standard `HTTPS_PROXY` variable instead. A local
SearXNG has its own outgoing proxy setting (`outgoing.proxies` in its `settings.yml`, see
[Web search](#web-search)).

### Browser (CDP)

Some sites build their pages with JavaScript or refuse simple HTTP clients. Tick
**Browser (CDP)** on a website, choose **Browser (CDP)** under Fetching in
[Crawler settings](#crawler-settings) for pages added from search, or pass `--browser` to
`python -m engine crawl`, to load pages in a real
browser that the engine controls over the Chrome DevTools Protocol.

The quickest is a headless Chrome in Docker or Podman:

```bash
make chrome                                   # on http://127.0.0.1:9222
make chrome CDP_PROXY=socks5://host:1080      # its traffic through a proxy
make chrome CDP_PORT=9333                     # another port; change Browser address to match
make chrome CDP_LANG=uk-UA,uk,en              # the languages it asks sites for (default uk,ru,en)
make chrome-stop
```

It runs `chromedp/headless-shell` and restarts with Docker. Inside the container, `127.0.0.1`
and `localhost` are the container itself: for a site on your own machine use the host's
address (with Docker on Linux usually `172.17.0.1`), and for a proxy on your machine too. The
browser keeps no logins between restarts. It asks sites for pages in `CDP_LANG`
(`Accept-Language` and `navigator.languages`; headless Chrome sends no language of its own),
like the crawler's plain HTTP requests; dates and numbers in scripts stay in `en-US`.

An engine that runs in a container itself cannot reach the browser at `127.0.0.1`, which is
its own container there. `make chrome`, `make searxng` and `make run-image` put their
containers on one network (`tinylm`, `NETWORK=` to change it) where they reach each other by
name: `make run-image` sets the browser address to `http://tinylm-chrome:9222` and SearXNG to
`http://tinylm-searxng:8080`. Run `make chrome` again if the browser was started before this
network existed. Chrome answers only requests addressed to an IP address or `localhost`, so
the engine looks the name up and uses the address. A **Browser address** saved in
[Crawler settings](#crawler-settings) wins over the one `make run-image` sets.

[docker-compose.yaml](../docker-compose.yaml) starts the engine image, SearXNG and the browser
together, already pointed at each other; see
[Docker Compose](deployment.md#docker-compose).

To log in to sites first, run your own Chrome or Chromium with a separate profile instead:

```bash
chromium --remote-debugging-port=9222 --user-data-dir=$HOME/.cache/tinylm-browser
# through a proxy:
chromium --remote-debugging-port=9222 --user-data-dir=$HOME/.cache/tinylm-browser \
  --proxy-server=socks5://127.0.0.1:1080
```

The separate `--user-data-dir` keeps this browser apart from your everyday profile; you can
log in to sites in it, and the crawler sees them as you do. If the browser listens elsewhere,
change **Browser address** in [Crawler settings](#crawler-settings) (or `TINYLM_CDP_URL`;
default `http://127.0.0.1:9222`). robots.txt, when followed, is still read over plain HTTP, and
so are files: the browser does not show a PDF (headless Chrome downloads it, a full one opens
its viewer), so a link to one, or one that redirects to one, is fetched over plain HTTP, with
the same rules for redirects and *Skip links matching*.

### Web search

The provider, its key and the site filters are chosen in [Search settings](#search-settings).
For the default, SearXNG (free, no key):

- `make searxng` starts it in Docker or Podman on `http://127.0.0.1:8888` and
  `make searxng-stop` stops it. Its settings are in `<data dir>/searxng/settings.yml`: choose
  search engines there or give it an outgoing proxy, then run `make searxng` again.
- To use a SearXNG you already run, put its address into Search settings (or
  `TINYLM_SEARXNG_URL`) and make sure `json` is listed in its `search.formats`.
- From the command line: `make search Q="elden ring review" INCLUDE=ign.com,gamespot.com` or
  `EXCLUDE=pinterest.com` overrides the saved site filters for that search.

### Hardware

- **CPU threads** in [Engine options](#engine-options), or `TINYLM_THREADS`: CPU threads for
  answers (default: physical cores, at most 8; more threads do not help generation and slow it
  down on CPUs with efficiency cores).
- `TINYLM_TORCH=auto make setup-engine` installs PyTorch with GPU support, for training on an
  NVIDIA GPU; `TINYLM_LLAMA=source` with `CMAKE_ARGS="-DGGML_CUDA=on"` builds llama.cpp for
  GPU answers (see the [README](../README.md#python-environment)).

## Where data is stored

Everything lives in `~/.local/share/tinylm-studio` (`TINYLM_DATA_DIR` to change):

| Path | Contents |
|---|---|
| `models/` | Downloaded and fine-tuned models, one folder each |
| `workspace/knowledge.db` | Collections, documents, saved websites, datasets and teachers with their API keys (SQLite) |
| `workspace/search-settings.json` | Search settings changed in the app, with the search API keys |
| `workspace/crawl-settings.json` | Crawler settings changed in the app |
| `workspace/training/` | Training runs: settings, progress, logs and checkpoints |
| `workspace/evaluations/` | Evaluation reports, one JSON file each |
| `workspace/exports/` | GGUF exports: settings, progress and logs |
| `workspace/uploads/`, `workspace/imports/` | Model files and collection exports being received; removed once installed (an upload left unfinished stays until deleted) |
| `tools/` | llama.cpp's GGUF converter, downloaded on the first export |
| `workspace/benchmarks/` | Reports of `make bench` |
| `embeddings/` | The embedding model used to search collections |
| `searxng/` | Settings of the local SearXNG |
| `venv/` | The engine's Python environment |
| `logs/engine.log` | The engine's log (see [Logs](#logs)) |

Only one engine can use the data folder at a time. If the app reports that the knowledge base
is locked, an old engine is still running: `pkill -f 'python -m engine'`.

## Command line

Everything the app does with data can also be done from a terminal (`make help` lists all
targets):

| Command | What it does |
|---|---|
| `make models` | List catalog and installed models |
| `make download MODEL=qwen3-0.6b` | Download a model |
| `make bench [MODEL=...]` | Measure answer speed of installed models; the report goes to `workspace/benchmarks/` |
| `make ingest COLLECTION=games FILES=~/docs` | Add files or folders to a collection |
| `make crawl COLLECTION=games URLS="https://..." [PAGES=50]` | Crawl websites into a collection (pages and depth default to Crawler settings); run again for the next new pages |
| `make search Q="elden ring review" [VIDEO=1] [ADD=games]` | Search the web, optionally adding the results |
| `make searxng` / `make searxng-stop` | Start or stop the local SearXNG |
| `make chrome [CDP_PROXY=...]` / `make chrome-stop` | Start or stop a headless Chrome in Docker for websites with Browser (CDP) |
| `make run-engine [PORT=8765] [ECHO=1]` | Run only the engine, for API clients |
| `make health` / `make info` | Check a running engine / show the paths and Python in use |
| `make demo-gif [SITE=https://...]` | Record the walkthrough GIFs, from crawling a website to chatting with the trained model, with English and Ukrainian captions ([how](demo.md)) |
| `make demo-api` | Record the API GIFs: the public endpoints tried in Swagger UI, with English and Ukrainian captions |
| `make demo-tour` | Record the tour GIFs: every tab, what can be added where and what each option is for, with English and Ukrainian captions |

More options are available directly, e.g. `python -m engine crawl --help`
(`--max-depth`, `--per-minute`, `--browser`, `--ignore-robots`; options left out come from
[Crawler settings](#crawler-settings)) and `python -m engine search --help`
(`--limit`, `--language`).

## Troubleshooting

### A gated model does not download

Gemma and Llama models are *gated*: Hugging Face serves them only to an account that has
accepted the model's license, and only when the download sends that account's token. The
Models screen shows the reason under the model. Older versions showed Hugging Face's raw error,
for example:

```text
403 Client Error. Cannot access gated repo for url
https://huggingface.co/google/gemma-3-1b-it/resolve/.../tokenizer.json.
Access to model google/gemma-3-1b-it is restricted and you are not in the authorized list.
Visit https://huggingface.co/google/gemma-3-1b-it to ask for access.
```

The HTTP status tells the two cases apart:

| Status | Shown as | Meaning |
|---|---|---|
| 401 | "... is gated and the engine has no Hugging Face token" | The download sent no token. |
| 403 | "Hugging Face refused access ... the token was sent" ("you are not in the authorized list") | The token arrived, but its account may not download this model yet. |

**401, no token:**

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   (type *Read*) and paste it under Settings › [Engine options](#engine-options) › **Access
   token**; it takes effect at once. Or put it into `.env` in the repository (`HF_TOKEN=hf_...`;
   `TINYLM_HF_TOKEN` works too) and start the app with `make run`: only `make` reads `.env`.
   A token saved by `hf auth login` is also picked up.
2. Retry the download.
3. The Models screen marks gated models in red while the engine finds no token, so you can
   check without downloading.

**403, the token was sent but access is refused:**

1. Open the model's page (the **Model page** link under the model on the Models screen),
   signed in with **the same account the token belongs to**, and accept the license
   ("Acknowledge license" / "Agree and access repository"). For Gemma access is granted at
   once; for some Llama models the request waits for approval, shown on the same page.
2. If the token is *fine-grained*, edit it at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and enable
   "Read access to contents of all public gated repos you can access". Without it the token is
   refused even after the license is accepted. A classic *Read* token needs nothing more.
3. Press **Download** again; there is no need to restart the app.

Each gated model has its own license: accepting Gemma 3 4B does not give access to Gemma 3 1B
or to Llama.

### An export fails with ModuleNotFoundError

For example, under the model on the Models screen:

```text
Export failed: ModuleNotFoundError while converting to GGUF: No module named 'sentencepiece'
```

The engine's Python environment lacks a package the code needs: the app installs the engine
only on its first start, so packages added later (here `sentencepiece`, added with GGUF export)
are not there until the environment is updated.

1. Stop the app and run `make setup-engine` in the repository. It installs what
   `engine/pyproject.toml` lists into the app's environment and keeps what is already there.
2. Start the app with `make run` and press **Export to GGUF** again.

Qwen models (all the catalog's Qwen 3 models) no longer need `sentencepiece` to export: their
tokenizer is `tokenizer.json`, and the export uses it directly. Models with a SentencePiece
tokenizer (`tokenizer.model`, e.g. Gemma) still need the package.

