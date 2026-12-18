# AI Recruitment Screening Assistant

A Python tool that helps HR teams screen job applications faster. It reads
application emails from Gmail, extracts the text of attached CVs, uses a local
LLM to structure the candidate's information, compares each candidate with the
job requirements, and produces a ranked report with evidence.

**The tool assists HR. It never makes a hiring decision and never rejects
anyone automatically.** Every result comes with the lines of the CV that
support it, so a person can check and overrule it.

## Workflow

```
Gmail (read-only)
  -> application emails          src/email_processor.py
  -> CV attachments (PDF/DOCX)   src/attachment_downloader.py
  -> clean CV text               src/text_extractor.py
  -> structured candidate info   src/ai_extraction.py  (Ollama, JSON output)
  -> requirement-by-requirement  src/matching.py       (rules + embeddings)
  -> Must-Have filter + ranking  src/ranking.py
  -> one report per job for HR   data/output/reports/<job_id>.json

All of it runs as one automated workflow:   src/pipeline.py  (python main.py)
  -> SQLite database             src/storage.py        (data/output/screening.db)
  -> REST API                    src/api.py            (FastAPI + Uvicorn)
  -> HR interface                ui/Home.py             (Streamlit, calls the API)
```

## Technologies

| Purpose | Technology |
|---|---|
| Email access | Gmail API, OAuth 2.0 (read-only scope), google-api-python-client |
| CV text | pypdf (PDF), python-docx (DOCX) |
| Information extraction | Ollama with a local LLM (`llama3.1`), structured JSON output |
| Semantic matching | Sentence Transformers `all-MiniLM-L6-v2`, cosine similarity |
| Storage | SQLite, pandas (tables and CSV) |
| Backend API | FastAPI, Pydantic (validation), Uvicorn |
| User interface | Streamlit (multi-page), requests, pandas |
| Testing | unittest, FastAPI TestClient, Streamlit AppTest |
| Configuration | `.env` file (python-dotenv) |

## Project structure

```
main.py                     runs the whole workflow (command line options)
requirements.txt
.env.example                template for your .env
job/
  job_description.txt       the job advert (free text)
  job_requirements.json     structured requirements, Must-Have or optional
                            (one *.json file per open job)
src/
  config.py                 loads settings from .env
  gmail_client.py           Gmail login (OAuth 2.0, read-only)
  email_processor.py        search, parse, duplicate tracking
  attachment_downloader.py  download and validate PDF / DOCX files
  text_extractor.py         PDF / DOCX -> clean text + candidate record
  job_description.py        load, validate and review job requirements
  ollama_client.py          connection to the local LLM
  ai_extraction.py          prompts, JSON validation, grounding check
  matching.py               embeddings, cosine similarity, matching rules
  ranking.py                Must-Have filtering, scoring, ranking, report
  storage.py                SQLite database: jobs, candidates, results, HR decisions
  pipeline.py               automated workflow: all steps joined, job linking,
                            duplicate CVs, error handling, run summary
  api.py                    FastAPI backend: jobs, screening, candidates, decisions
ui/
  Home.py                   Streamlit home page: start screening, statistics
  pages/                    Create Job, Requirements, Candidates, Candidate Details
  api_client.py             calls the API with requests (one place for errors)
  common.py                 shared page helpers and labels
tests/
  test_*.py                 automated tests (run offline)
  test_api.py               API endpoints (valid and invalid input) + full workflow
  test_ui.py                every Streamlit page against a running API
  live_extraction_check.py  runs the real LLM on the sample data
  sample_candidates.py      three fictional candidates for the tests
  sample_data/              sample CVs and a second job description
data/                       downloaded CVs and results (ignored by git)
```

## Installation

Requirements: Python 3.10+, [Ollama](https://ollama.com), a Google account.

```powershell
git clone <your repository URL>
cd ai-recruitment-assistant
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env               # macOS / Linux: cp .env.example .env
ollama pull llama3.1
python -m tests.test_setup
```

The last command should print `[ok]` for every library and `All good!`.

## Gmail setup (once)

1. Open <https://console.cloud.google.com> and create a project.
2. **APIs & Services -> Library** -> search "Gmail API" -> **Enable**.
3. **APIs & Services -> OAuth consent screen**: user type **External**, then
   add your own Gmail address under **Test users**.
4. **Credentials -> Create credentials -> OAuth client ID** -> application
   type **Desktop app**.
5. Download the JSON file, rename it to exactly `credentials.json` and put it
   in the project folder (next to `requirements.txt`).
6. Run `python -m src.gmail_client`. A browser window opens; approve the
   permission "View your email messages and settings".

Expected output:

```
[ok] Connected to: your.address@gmail.com
[ok] Total messages: 36
```

A `token.json` file is created so you do not log in again. The app requests
only the `gmail.readonly` scope: it cannot send, delete or modify email.

## Usage

```powershell
python main.py                    # collect new CVs from Gmail and screen them
python main.py --offline          # screen the CVs already stored, no Gmail
python main.py --max-emails 20    # read at most 20 new emails this run
python main.py --details          # also print the evidence per candidate
python main.py --top 10           # shortlist the best 10 (default 20, 0 = all)
```

One run of the automated workflow (`src/pipeline.py`):

1. **Loads the open jobs** - every `*.json` file in `job/` is one job.
2. **Collects new CVs from Gmail** - for every new application email it links
   the email to a job, downloads the PDF/DOCX files, skips CVs it has already
   stored, extracts the text and stores a record in `data/output/extracted/`.
3. **Extracts candidate information** with the local LLM for every stored CV
   that has not been analysed yet.
4. **Matches and ranks** the candidates of each job and saves one report per
   job in `data/output/reports/<job_id>.json`.
5. **Saves the results**: a JSON and CSV report per job, and every job,
   candidate and requirement result in the SQLite database
   `data/output/screening.db` (see "Saved results" below).
6. **Saves a run summary** in `data/output/last_run.json` and prints it.

## Running the application (API + interface)

HR normally works in the browser. Open **two terminals** in the project folder
(both with the virtual environment activated):

```powershell
# Terminal 1 - the backend API
uvicorn src.api:app --reload
```

```powershell
# Terminal 2 - the HR interface
streamlit run ui/Home.py
```

The interface opens at <http://localhost:8501>. The API's interactive
documentation, where every endpoint can be tried, is at
<http://127.0.0.1:8000/docs>. Ollama must be running for job creation and CV
analysis.

### The interface (Streamlit)

| Page | What HR does there |
|---|---|
| **Home** | Start the CV screening (Gmail on/off, max emails, shortlist size), see the last run and the statistics per job |
| **Create Job** | Paste a job description; the AI extracts the requirements |
| **Requirements** | Review the extracted requirements and tick the Must-Haves |
| **Candidates** | Ranked table per job, filter by group or shortlist, download as CSV, click a row to open it |
| **Candidate Details** | Contact data, score, missing Must-Haves, every requirement with its evidence from the CV, extracted CV information, download of the original CV, and the decision **Shortlist / Review Later / Reject** with a note |

The pages never touch files or the database themselves: they call the API with
`requests` (`ui/api_client.py`). Set `API_URL` in `.env` if the API runs
elsewhere.

### The API (FastAPI)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Is the API running, how many jobs are open |
| GET | `/jobs` | Open jobs with requirements and candidate counts |
| POST | `/jobs` | Create a job from a description (AI extraction), or with your own requirements |
| GET | `/jobs/{job_id}` | One job |
| PUT | `/jobs/{job_id}/must-haves` | Choose the Must-Have requirements |
| GET | `/jobs/{job_id}/candidates` | Ranked candidates, `?group=qualified\|needs_review\|not_qualified&shortlisted=true` |
| GET | `/jobs/{job_id}/statistics` | Counts per group, shortlist and HR decision |
| POST | `/screening` | Run the workflow: Gmail -> CVs -> AI -> matching -> ranking -> database |
| GET | `/screening/last` | Summary of the last run |
| GET | `/candidates/{id}` | Candidate with every requirement result and its evidence |
| GET | `/candidates/{id}/cv` | Download the original CV file |
| PUT | `/candidates/{id}/decision` | `pending`, `shortlist`, `review_later` or `reject`, with a note |

Requests and responses are validated with Pydantic. Errors are answered with a
clear message instead of a crash:

| Status | When |
|---|---|
| 404 | Unknown job or candidate, no run yet, CV file missing |
| 409 | A job with this id already exists |
| 422 | Invalid input: missing title, description too short, unknown category or decision, unknown requirement id, no open job to screen |
| 503 | Ollama is not running when a job description must be analysed |
| 500 | The screening failed unexpectedly (message included; the API keeps running) |

The API reuses the functions of the earlier steps (`ai_extraction`,
`job_description`, `pipeline`, `storage`), so the command line (`python
main.py`) and the interface always give the same results.

### Linking a CV to the right job

Each job file may have a `job_id` and a list of `keywords`:

```json
{"job_id": "python-developer", "job_title": "Python Developer",
 "keywords": ["python developer", "python engineer", "backend developer"],
 "requirements": [...]}
```

The email subject is checked first, then the body, then the attachment names,
for the job title or one of its keywords. If only one job is open, every
application goes to it. If an email names no job or several jobs, the CV is
stored but listed under "not linked to an open job" for HR to decide; the
program never guesses.

### No duplicates

- **Emails**: processed message IDs are stored in `data/processed_ids.json`.
- **CV files**: every CV gets a SHA-256 fingerprint of its content. The same
  file for the same job (sent twice, or re-read after a retry) is stored once.
- **AI extraction**: a CV that already has candidate information is not sent
  to the LLM again.

### Error handling

One bad email, file or CV never stops the run; the problem is listed in the
run summary instead.

| Problem | What happens |
|---|---|
| Unsupported or corrupted attachment | Skipped and reported; the email is marked processed |
| Network error while downloading | Email is *not* marked processed and is tried again next run |
| Scanned / empty CV | Stored and placed in "Needs further review" |
| Gmail login or API failure | Gmail step skipped; CVs already stored are still screened |
| Ollama not running | CVs are kept; they are analysed on the next run when Ollama is back |
| LLM error on one CV | That CV goes to manual review; the others continue |
| Matching error on one CV | That CV goes to "Needs further review" with the error |
| Broken job or record file | Skipped with a warning |

Each step can also be run on its own:

| Command | What it does |
|---|---|
| `python -m src.gmail_client` | Test the Gmail connection |
| `python -m src.email_processor` | List new application emails |
| `python -m src.attachment_downloader` | Download their CV attachments |
| `python -m src.text_extractor <file>` | Show the cleaned text of one CV |
| `python -m src.job_description` | Show the job requirements |
| `python -m src.job_description --review` | Let HR choose the Must-Haves |
| `python -m src.ollama_client` | Test the Ollama connection |
| `python -m src.ai_extraction job` | Extract requirements from the job text |
| `python -m src.ai_extraction cvs` | Extract information from stored CVs |
| `python -m src.matching` | Requirement-by-requirement results |
| `python -m src.ranking` | Must-Have filtering and ranking report |
| `python -m src.pipeline` | The automated workflow (same as `python main.py`) |
| `python -m src.storage` | Show the jobs and candidates stored in the database |

An email counts as an application when it has a PDF or DOCX attachment and
mentions an application-related word. The Gmail search itself is set by
`GMAIL_QUERY` in `.env`. Delete `data/processed_ids.json` to read every email
again (CVs already stored are still recognised as duplicates).

## How candidates are evaluated

For every requirement a candidate gets one of:

- **Meets the Requirement**
- **Partially Meets the Requirement**
- **Does Not Meet the Requirement**

each with an explanation and evidence quoted from the CV. If nothing in the CV
supports a requirement the evidence reads **No evidence found**.

Rules and semantic similarity are combined:

| Category | Rule | Semantic similarity |
|---|---|---|
| Skill | Skill from the CV (or another name for it) is named in the requirement; every tool in "Excel and SQL" must be found | Otherwise the closest skill or sentence by meaning |
| Experience | Years of related jobs vs. the minimum | Decides which jobs are related |
| Education | Degree level (diploma < bachelor < master < PhD) | Decides whether the field matches |
| Language | Language listed, level compared | - |
| Certification | Certificate named in the requirement | Otherwise the closest certificate |

Each requirement is evaluated separately, and the finalised matching adds:

- **Other names for skills**: "Postgres" counts as "PostgreSQL", "GitHub" shows
  "Git", "MS Excel" counts as "Excel" (list in `SKILL_ALIASES`, `src/matching.py`).
- **Requirements with several tools**: "Advanced Excel and SQL" is only met when
  both are found; with SQL alone the result is "Partially Meets" and the
  explanation says "No evidence found for: Advanced Excel". Alternatives joined
  by "or" ("Power BI or Tableau") need only one of them.
- **Unmet Must-Haves per candidate**: every match lists `unmet_must_haves`
  (no evidence), `partial_must_haves` (HR decides) and `manual_must_haves`
  (could not be evaluated), each with its explanation, plus
  `all_must_haves_met`.
- **Errors**: if one requirement cannot be evaluated, it is marked for HR to
  check by hand and the other requirements are still checked. Such a
  requirement never counts as a missing Must-Have.
- **Offline fallback**: if the embedding model cannot be loaded (for example no
  internet on the first run), a keyword-based similarity is used and the
  report says so (`similarity_method`). Results are less accurate in this mode.

Candidates are then placed in three groups:

1. **Meets all Must-Have requirements** - ranked best first (see below).
2. **Needs further review** - a Must-Have is only partially met, could not be
   checked automatically, or the CV could not be read.
3. **Does not meet one or more Must-Have requirements** - kept in the report
   with the reasons, the fewest missing Must-Haves first; not rejected
   automatically.

Score (0-100): Meets = 1 point, Partially = 0.5, Does Not Meet = 0, and a
Must-Have weighs twice an optional requirement.

### Filtering and ranking

- Must-Have and Preferred (optional) requirements are kept apart: the report
  lists both, and every candidate shows e.g. `must_haves_met 5/5` and
  `preferred_met 2/3`.
- Qualified candidates all meet every Must-Have, so they are ranked by the
  remaining requirements: the **Preferred score** (0-100, Preferred only),
  then the overall score.
- The best qualified candidates form the **shortlist**: Top 20 by default,
  set with `SHORTLIST_SIZE` in `.env` or `python main.py --top N`
  (0 = all qualified candidates).
- Every job gets two files in `data/output/reports/`:
  - `<job_id>.json`: the full report with every result and its evidence
    (loaded back with `ranking.load_report`);
  - `<job_id>.csv`: one row per candidate (group, rank, shortlisted, scores,
    missing Must-Haves...), built with pandas (`ranking.candidates_table`) and
    ready for Excel or the user interface.

## Saved results

Everything the user interface needs is kept in one SQLite file,
`data/output/screening.db` (set with `DB_PATH`), managed by `src/storage.py`:

| Table | One row per | Contents |
|---|---|---|
| `jobs` | job | title, requirements (Must-Have and Preferred) |
| `candidates` | candidate per job | name, email, phones, Gmail message, **original CV file**, extracted information, group, rank, scores, shortlist, HR decision and note |
| `match_results` | candidate per requirement | status, explanation, evidence lines from the CV, similarity, method |

- **No duplicate candidates**: a candidate is identified by the job plus the
  sender's email (or the CV fingerprint when there is no email). Screening
  again updates the existing row, and a newer CV from the same person for the
  same job replaces the older one instead of adding a second candidate.
- **HR's decision** (`shortlist`, `review_later`, `reject`, default `pending`)
  is kept when the candidates are screened again.
- Reading functions for the API and the interface: `list_jobs`,
  `get_candidates` (filter by group or shortlist), `get_candidate` (with every
  result and its evidence), `candidates_dataframe` (pandas), `statistics`,
  and `set_hr_decision`.
- `python -m src.storage` prints what is stored.

## Protection against invented information

- The LLM only extracts; scoring is done by rules and embeddings.
- The prompt forbids guessing, and a JSON schema fixes the answer's structure.
- Every extracted item must appear in the CV text. Items that do not are moved
  to an `unverified` list and are not used.
- A requirement is never counted as met without a supporting line from the CV.
- Wish statements such as "interested in learning Python" are not evidence.

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

Only the API and the interface:

```powershell
python -m unittest tests.test_api tests.test_ui -v
```

About 270 tests covering the API endpoints with valid and invalid input
(FastAPI TestClient), the full workflow from a new job description through
Gmail collection, screening and ranking to HR's decision, every Streamlit
page against a running API (Streamlit AppTest), the automated workflow, saving and loading results, final matching against two job
descriptions, filtering, ranking and the shortlist, email processing, attachment download (PDF and DOCX), text
extraction, job description handling, JSON validation, AI extraction, rule
based matching, embeddings, cosine similarity, Must-Have filtering and
ranking. They use a fake Gmail service, a fake LLM and temporary folders, so they need neither
credentials nor Ollama. The matching tests load the real embedding model
(downloaded once, about 90 MB).

To check the real LLM on the sample CVs and job descriptions:

```powershell
python -m tests.live_extraction_check
```

Sample candidates (`tests/sample_data/`), against the Python Developer job:

| Candidate | Met | Partial | Not met | Group |
|---|---|---|---|---|
| Layla Haddad (strong) | 12 | 0 | 0 | Meets all Must-Haves, score 100 |
| Omar Khalil (partial) | 4 | 6 | 2 | Needs further review |
| Rana Mansour (weak) | 1 | 0 | 11 | Does not meet Must-Haves |

A second job (`tests/sample_data/job_data_analyst.json`) and a fourth CV
(Hala Nasser, data analyst) check that the same candidates are judged
differently for a different job: against the Data Analyst job only Hala meets
every Must-Have, while Layla gets "Partially Meets" for "Advanced Excel and
SQL" (no Excel) and "Does Not Meet" for Power BI / Tableau.

All names, companies and CVs in this repository are fictional test data.

## Security and privacy

- `credentials.json`, `token.json`, `.env`, the database (`*.db`) and the CVs
  and results under `data/` are listed in `.gitignore`. Never commit them.
  Check before pushing: `git status` must not show any of them.
- Gmail access is read-only.
- CVs are processed locally: the LLM (Ollama) and the embedding model both run
  on your own computer, so candidate data is not sent to an AI service.
- Attachment names from emails are sanitised, and file contents are checked
  before saving (real PDF header / real DOCX archive, 10 MB limit).

## Known limitations

- The keyword fallback used without the embedding model does not understand
  meaning ("version control" vs "GitHub"); install the model for real use.

- Scanned PDFs have no text layer and are flagged for manual review (no OCR).
- Old `.doc` files are not supported, only `.docx`.
- Similarity values between 0.35 and 0.40 are noisy and can produce a loose
  "Partially Meets"; the quoted evidence makes these easy to spot.
- The similarity thresholds were tuned on the sample CVs. Adjust them in
  `.env` (`SIMILARITY_MEETS`, `SIMILARITY_PARTIAL`, `SIMILARITY_RELEVANT`).
- The LLM takes 30-60 seconds per document on a laptop, so a screening of
  many new CVs keeps the "Start screening" button busy for minutes.
- The API has no login: run it on your own computer only (the default
  `127.0.0.1`), not on a public server.

## Troubleshooting

| Problem | Fix |
|---|---|
| `'credentials.json' not found` | Wrong name or folder. Check it is not `credentials.json.json`. |
| `Error 403: access_denied` at login | Add your address under OAuth consent screen -> Test users. |
| `invalid_grant` after about a week | Delete `token.json` and run again (test-mode tokens expire). |
| `No new application emails found` | Loosen `GMAIL_QUERY` in `.env`, or delete `data/processed_ids.json`. |
| `Cannot reach the API at http://127.0.0.1:8000` (interface) | Start the API first: `uvicorn src.api:app --reload`. |
| `The AI model is not available` (creating a job) | Start Ollama; or add the requirements by hand through `POST /jobs`. |
| `streamlit` / `uvicorn` not recognised | Activate the virtual environment and run `pip install -r requirements.txt`. |
| `Cannot reach Ollama` | Start the Ollama app or run `ollama serve`. |
| `Model 'llama3.1' is not downloaded` | Run `ollama pull llama3.1`. |
| `running scripts is disabled` (PowerShell) | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
