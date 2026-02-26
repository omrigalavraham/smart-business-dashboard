<div align="center">

# 📊 Smart Business Dashboard

### AI-Powered Business Intelligence Platform

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

> **Turn raw business data into actionable insights — powered by AI.**
>
> Upload any sales file (Excel/CSV), and the AI automatically maps your columns, cleans your data, and generates a full analytics dashboard with 10+ interactive modules.

<img src="https://raw.githubusercontent.com/catppuccin/catppuccin/main/assets/palette/macchiato.png" width="600" />

</div>

---

## 🌟 Key Features

| Feature | Description |
|---------|-------------|
| 🤖 **AI Column Mapping** | GPT-4o automatically detects and maps your file columns to the required schema — supports Hebrew, English, and mixed formats |
| 📁 **Multi-Source Data** | Upload Excel/CSV files, merge multiple files, or connect directly to PostgreSQL / MySQL / SQL Server |
| 📊 **10 Analytics Modules** | Overview, Sales, Profitability, Inventory, Turnover, Simulation, Anomaly Detection, Customer Analysis, AI Chat, Forecasting |
| 💬 **AI Chat Assistant** | Ask questions in natural language — the AI writes and runs Pandas code to answer, including generating Plotly charts |
| 🔮 **Demand Forecasting** | Prophet-based time-series forecasting with automatic model evaluation |
| 🧪 **Monte Carlo Simulation** | Run "what-if" scenarios on your supply chain and inventory |
| 🚨 **Anomaly Detection** | Statistical outlier detection using Z-score analysis |
| 📄 **PDF Report Export** | Generate professional Hebrew-supported PDF reports with charts and tables |
| 🔄 **Smart Caching** | Column mappings are cached per file hash — no re-mapping on re-upload |
| 🎬 **Animated UI** | Lottie-powered loading animations with a polished user experience |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ Overview  │ │  Sales   │ │Profitab. │ │Inventory │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ Turnover │ │Simulation│ │ Anomaly  │ │Customers │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│  ┌──────────┐ ┌──────────┐                               │
│  │ AI Chat  │ │Forecasting│                              │
│  └──────────┘ └──────────┘                               │
├─────────────────────────────────────────────────────────┤
│                   Processing Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │  AI Mapper   │  │ Data Handler │  │  AI Agent    │   │
│  │  (GPT-4o)    │  │  (Pandas)    │  │ (LangChain)  │   │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
├─────────────────────────────────────────────────────────┤
│                    Data Sources                           │
│  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐        │
│  │ Excel  │  │  CSV   │  │ SQL DB │  │ Merge  │        │
│  └────────┘  └────────┘  └────────┘  └────────┘        │
└─────────────────────────────────────────────────────────┘
```

---

## 📸 Dashboard Modules

### 1. 🚀 Executive Overview
- Revenue, profit, and inventory KPIs with delta comparison to previous periods
- Monthly revenue trend chart with YoY comparison
- Top products and category breakdown
- Agent performance ranking

### 2. 📈 Sales Analysis
- Interactive time-series charts (monthly, quarterly, yearly)
- Product-level drill-down with Pareto analysis
- Customer segmentation by revenue contribution
- Filterable by date range, agent, and product

### 3. 💰 Profitability Analysis
- Gross margin analysis per product and category
- Cost vs. revenue scatter plots
- Historical cost tracking with multi-year support
- Profit margin trend visualization

### 4. 📦 Inventory Analysis
- Stock status monitoring (in-stock, out-of-stock, low-stock)
- Dead stock identification
- Stock value distribution
- Reorder point alerts

### 5. 🔄 Turnover Analysis
- Inventory turnover rate per product
- Days of supply calculation
- Fast/Medium/Slow/Dead velocity classification
- Optimization recommendations

### 6. 🧪 Simulation Engine (Monte Carlo)
- Supply chain "what-if" scenarios
- Configurable parameters (lead time, demand variability, service level)
- Baseline vs. scenario comparison
- Visual KPI impact analysis

### 7. 🚨 Anomaly Detection
- Z-score based outlier detection on sales and quantities
- Configurable sensitivity threshold
- Visual highlighting of anomalous transactions
- Per-product anomaly drill-down

### 8. 👥 Customer & Agent Analysis
- Customer lifetime value ranking
- Agent performance comparison
- Revenue distribution by customer
- Trend analysis per agent

### 9. 💬 AI Chat Assistant
- Natural language queries on your data
- Powered by LangChain + GPT-4o Pandas Agent
- Generates interactive Plotly charts on demand
- Conversation memory within session

### 10. 🔮 Demand Forecasting
- Facebook Prophet time-series forecasting
- Automatic train/test split with MAPE evaluation
- Configurable forecast horizon
- Confidence interval visualization

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- OpenAI API Key (for AI features)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/omrigalavraham/final_project-.git
cd final_project-

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-your-key-here

# 5. Run the application
streamlit run app.py
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes* | OpenAI API key for AI mapping and chat (*fallback to fuzzy matching without it) |

---

## 📁 Project Structure

```
├── app.py                 # Main application entry point & state machine
├── ai_mapper.py           # AI-powered column mapping (GPT-4o + fuzzy fallback)
├── ai_agent.py            # LangChain Pandas Agent for natural language queries
├── data_handler.py        # Data loading, cleaning, merging & aggregation
├── page_functions.py      # All 10 dashboard page implementations
├── pdf_generator.py       # Hebrew-supported PDF report generation
├── requirements.txt       # Python dependencies
├── .streamlit/
│   └── config.toml        # Streamlit theme configuration
└── Dashboard.json         # Lottie animation for loading screen
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | Streamlit, Plotly, Streamlit Option Menu, Lottie |
| **AI/ML** | OpenAI GPT-4o, LangChain, Facebook Prophet, scikit-learn, SciPy |
| **Data** | Pandas, NumPy, SQLAlchemy |
| **Database Support** | PostgreSQL, MySQL, SQL Server |
| **Reporting** | ReportLab (PDF), Kaleido (chart export) |
| **Language** | Full Hebrew (RTL) + English support |

---

## 🔧 How It Works

### AI Column Mapping Pipeline
```
User uploads file → Header auto-detection → Column extraction
    → GPT-4o semantic matching → Fuzzy fallback for unmapped columns
    → User confirmation UI → Cache mapping by file hash
```

### Data Processing Pipeline
```
Raw file → Smart header detection → Column mapping → Data cleaning
    → Numeric normalization → Date parsing (incl. Excel serial dates)
    → Summary row removal → Inventory merge → Aggregation
    → Product velocity classification → Session state storage
```

---

## 📋 Supported File Formats

| Format | Sales | Inventory | Notes |
|--------|-------|-----------|-------|
| `.xlsx` | ✅ | ✅ | Full support including multi-sheet |
| `.csv` | ✅ | ✅ | Auto-encoding detection |
| `.xls` | ✅ | ✅ | Legacy Excel format |
| SQL | ✅ | — | PostgreSQL, MySQL, SQL Server |

---

## 🌐 Language Support

The dashboard is built with **full Hebrew (RTL) support**, including:
- Hebrew UI labels and navigation
- BiDi text rendering in PDF exports
- Hebrew column name recognition in AI mapping
- RTL-aware chart labels

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with ❤️ by [Omri Galav Raham](https://github.com/omrigalavraham)**

*Smart Business Dashboard — From Raw Data to Business Insights in Minutes*

</div>
