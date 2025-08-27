# LLM-as-a-Judge Data Mapping Validator

This project is an interactive Streamlit application for validating healthcare data mappings using Google Gemini LLM with schema-based rules, reinforcement learning, and human-in-the-loop feedback systems.

## Project Structure

### Main Files
- **`streamlit_app.py`** - Interactive Streamlit web application with all LLM-as-a-Judge functionalities, human feedback system, and reinforcement learning
- **`clean_data_mapping_evaluator_gemini.ipynb`** - Complete LLM-as-a-Judge notebook without Streamlit (standalone validation)

### Input Files (JSON)
The following JSON files in the root directory are input files for the LLM-as-a-Judge system:
- **`claims_output_from_source_1.json`** - Output mappings file that needs validation
- **`claims_source_1.json`** - Source data schema/dictionary 
- **`claims_target.json`** - Target data schema/dictionary

### Output Folders
- **`feedback_storage/`** - Used by clean_data_mapping_evaluator_gemini.ipynb notebook to store human feedback and engineer corrections for reinforcement learning
  - `contexts/` - Dataset-specific context files for reinforcement learning
  - `feedback_logs/` - Historical feedback logs by dataset type
- **`output_gemini_##/`** - used by clean_data_mapping_evaluator_gemini.ipynb notebook that contains LLM validation outputs, corrected mappings, and detailed logs
  - `corrected_output_*.json` - LLM-corrected mapping files
  - `validation_logs_*.json` - Detailed validation reasoning and analysis
  - `corrected_output_*.txt` - Human-readable validation summaries
- **`temp_feedback_storage/`** - for used by streamlit_app.py file to store the context and feedback logs

## Features
- 🤖 **LLM Validation**: Google Gemini-powered validation with healthcare domain expertise
- 📊 **Schema Validation**: Comprehensive source/target schema compliance checking
- 🧠 **Reinforcement Learning**: Learn from human feedback to improve future validations
- 👥 **Human-in-the-Loop**: Direct field editing and validation review with feedback collection
- 📈 **Analytics Dashboard**: Validation metrics, feedback trends, and performance insights
- 💾 **Export Capabilities**: Download corrected mappings, validation logs, and feedback reports

## Requirements
- Python 3.10+
- Google Gemini API key
- Required packages listed in `requirements.txt`

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/llm-judge.git
cd llm-judge

# (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install streamlit pandas google-generativeai numpy openpyxl
```

## How to Execute the Streamlit App

### 1. Start the Application
```bash
streamlit run streamlit_app.py
```

### 2. Open in Browser
Navigate to [http://localhost:8501](http://localhost:8501)

### 3. Configure API Key
- In the sidebar, enter your Google Gemini API key
- The system will verify the connection

### 4. Upload Files
**Upload Required Files (in order):**
1. **Mappings JSON** - Your output mappings file (e.g., `claims_output_from_source_1.json`)
2. **Source Schema JSON** - Source data dictionary (e.g., `claims_source_1.json`) 
3. **Target Schema JSON** - Target schema definition (e.g., `claims_target.json`)
4. **Engineer Feedback JSON** (Optional) - Previous feedback for reinforcement learning

### 5. Run Validation
- Configure validation settings (max mappings, debug mode, reinforcement learning)
- Click "🤖 Start LLM Validation"
- Switch to "Validation Results" tab to monitor progress

### 6. Review & Provide Feedback
- **Human Feedback Tab**: Review validation results and provide corrections
- **Direct Field Editor**: Make direct corrections to specific mappings
- **Validation Review**: Rate LLM performance and provide detailed feedback

### 7. Download Results
- **Download Tab**: Get corrected mappings, validation logs, and feedback reports
- **Preview**: View outputs before downloading

## Using the Jupyter Notebook

For standalone validation without the web interface:

```bash
# Launch Jupyter
jupyter notebook clean_data_mapping_evaluator_gemini.ipynb

# Follow the notebook cells to:
# 1. Load your input JSON files
# 2. Configure the LLM validation
# 3. Run validation on your mappings
# 4. Export results
```

## Workflow

1. **Upload** your mapping files and schemas
2. **Validate** mappings using LLM with healthcare expertise
3. **Review** validation results and provide human feedback
4. **Correct** any issues using the direct field editor
5. **Download** corrected mappings and validation reports
6. **Learn** from feedback to improve future validations

## Reinforcement Learning

The system learns from your feedback:
- **Dataset-Specific Learning**: Separate contexts for different dataset types
- **Field-Level Feedback**: Targeted improvements for specific field mappings
- **Historical Context**: Uses past corrections to improve future validations
- **Continuous Improvement**: Each feedback session enhances the system's accuracy

## Output Files

After validation, you'll find:
- **Corrected Mappings**: JSON files with LLM corrections and human feedback integrated
- **Validation Logs**: Detailed reasoning for each mapping decision
- **Feedback Reports**: Summary of human feedback and system improvements
- **Analytics Data**: Performance metrics and validation trends

## Support

For issues or questions:
1. Check the validation logs for detailed error information
2. Review the analytics dashboard for system performance
3. Examine the feedback storage for historical context

