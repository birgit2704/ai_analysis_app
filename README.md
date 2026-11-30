<div align="center">

# ✦ AI Data Analysis Assistant · KI-Datenanalyse-Assistent

**[🇬🇧 English](#-english)** · **[🇩🇪 Deutsch](#-deutsch)**

</div>

---

## 🇬🇧 English

A minimalist, theme-adaptive Streamlit web application powered by a **LangChain tool-calling agent** and **OpenAI (`gpt-4o-mini`)**. Upload any `.csv` or `.xlsx` dataset and explore patterns, distributions, missing values, and correlations using natural language—grounded strictly in verified Pandas computations.

### Key Features

* **Tool-Grounded AI Analyst:** Equipped with 5 custom Pandas tools (`dataframe_overview`, `missing_values`, `column_summary`, `grouped_analysis`, and `correlation_analysis`) so every statistic is computed directly from the data rather than estimated by the LLM.
* **Instant KPI Strip:** Displays row count, column count, and missing-data percentage immediately upon file upload.
* **Distraction-Free Workspace:** Organizes **Ask AI**, **Data Preview**, and **Agent Trace** into clean tabs, keeping the LLM's step-by-step tool calls transparent without cluttering the main view.
* **Demo-Ready UX:** Includes one-click sample prompt pills, structured Markdown insights with highlighted column badges, one-click `.md` report downloads, raw Markdown copy support, and instant analysis reset.
* **Theme-Adaptive UI:** Custom CSS using `Inter` and `JetBrains Mono` that automatically adapts to both Dark and Light modes.

### Tech Stack

* **Frontend & UI:** Streamlit, Custom CSS (`Inter` & `JetBrains Mono`)
* **AI & Agent Orchestration:** LangChain (`create_agent`, `@tool`), OpenAI API (`gpt-4o-mini`)
* **Data Processing:** Python, Pandas, OpenPyXL

### 📁 Project Structure

```text
├── .streamlit/
│   └── config.toml        # Default dark theme & indigo accent configuration
├── app.py                 # Main Streamlit application & LangChain data agent
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
└── README.md              # Bilingual project documentation
```
### Getting Started
Clone the repository

```Bash
git clone [https://github.com/birgit2704/](https://github.com/birgit2704/)<your-repo-name>.git
cd <your-repo-name>
```
Create and activate a virtual environment

```Bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```
Install dependencies

```Bash
pip install -r requirements.txt
Configure your OpenAI API key
```
Create a .env file in the project root and add your key:

```Code-Snippet
OPENAI_API_KEY=your_openai_api_key_here
```
Run the application

```Bash
streamlit run app.py
```

## 🇩🇪 Deutsch
Eine minimalistische, design-adaptive Streamlit-Webanwendung auf Basis eines LangChain-Tool-Calling-Agenten und OpenAI (gpt-4o-mini). Laden Sie beliebige .csv- oder .xlsx-Datensätze hoch und untersuchen Sie Muster, Verteilungen, fehlende Werte und Korrelationen in natürlicher Sprache – gestützt auf verifizierte Pandas-Berechnungen.

### Hauptfunktionen
- **Tool-gestützter KI-Analyst:** Ausgestattet mit 5 maßgeschneiderten Pandas-Tools (dataframe_overview, missing_values, column_summary, grouped_analysis und correlation_analysis), sodass jede Kennzahl direkt aus den Daten berechnet und nicht vom Sprachmodell geschätzt wird.

- **Sofortige KPI-Übersicht:** Zeigt Zeilenanzahl, Spaltenanzahl und den Anteil fehlender Werte unmittelbar nach dem Hochladen der Datei an.

- **Ablenkungsfreier Arbeitsbereich:** Gliedert Ask AI, Data Preview und Agent Trace in übersichtliche Tabs, wodurch die Tool-Aufrufe des Agenten nachvollziehbar bleiben, ohne die Hauptansicht zu überladen.

- **Präsentationsfreundliche UX:** Bietet Ein-Klick-Beispielfragen, strukturierte Markdown-Analysen mit hervorgehobenen Spaltennamen, direkten .md-Berichtsexport, eine Kopierfunktion für reines Markdown sowie einen schnellen Reset-Button.

- **Design-adaptive Oberfläche:** Individuelles CSS mit Inter und JetBrains Mono, das sich automatisch an den Dark- und Light-Mode anpasst.

### Tech-Stack
- **Frontend & UI:** Streamlit, Custom CSS (Inter & JetBrains Mono)

- **KI & Agenten-Orchestrierung:** LangChain (create_agent, @tool), OpenAI API (gpt-4o-mini)

- **Datenverarbeitung:** Python, Pandas, OpenPyXL

### 📁 Projektstruktur
```Plaintext
├── .streamlit/
│   └── config.toml        # Standard-Dark-Theme & Indigo-Akzentfarbe
├── app.py                 # Hauptanwendung in Streamlit & LangChain-Datenagent
├── requirements.txt       # Python-Abhängigkeiten
├── .env.example           # Vorlage für Umgebungsvariablen
└── README.md              # Zweisprachige Projektdokumentation
```
### Installation & Start
Repository klonen

```Bash
git clone [https://github.com/birgit2704/](https://github.com/birgit2704/)<your-repo-name>.git
cd <your-repo-name>
```
Virtuelle Umgebung erstellen und aktivieren

```Bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```
Abhängigkeiten installieren

```Bash
pip install -r requirements.txt
OpenAI API-Schlüssel hinterlegen
```
Erstellen Sie eine .env-Datei im Hauptverzeichnis und fügen Sie Ihren Schlüssel hinzu:

```Code-Snippet
OPENAI_API_KEY=ihr_openai_api_key
```
Anwendung starten

```Bash
streamlit run app.py
```
