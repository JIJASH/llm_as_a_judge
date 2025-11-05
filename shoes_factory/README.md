# 👟 Shoe Factory Invoice Validation System

## Enhanced Chain-of-Thoughts LLM-as-a-Judge for Invoice Processing

This system validates invoice processing transformations using a powerful **Chain-of-Thoughts methodology** with Google Gemini AI to ensure business rules, data transformations, and calculation accuracy. The enhanced validation system is specifically designed to prevent LLM hallucination and detect subtle data corruption issues.

## 🧠 Enhanced Chain-of-Thoughts Methodology

### **Multi-Phase Validation Framework**

#### **Phase 1: Forensic Source Data Analysis** 🔍
- Examines every field for OCR artifacts and data quality issues
- Detects encoding problems, unusual characters, and formatting inconsistencies
- Identifies potential data type mismatches and suspicious patterns
- Maps data relationships and dependencies

#### **Phase 2: Transformation Rule Interpretation** 📋
- Parses transformation rules with mathematical precision
- Understands complex rule sequences and conditional logic
- Maps source fields to transformation functions
- Predicts expected outcomes based on business rules

#### **Phase 3: Target Data Examination** 🎯
- Analyzes target data structure and value consistency
- Checks for incomplete cleaning and over-processing artifacts
- Validates data type consistency and business logic compliance
- Examines calculated fields for mathematical accuracy

#### **Phase 4: Step-by-Step Transformation Validation** ⚙️
- **SOURCE → RULE → TARGET chain analysis** for every field
- **Micro-level validation**: Character-by-character comparison
- **Contextual validation**: Business sense and relationship consistency
- **Mathematical verification**: Exact calculation checking

#### **Phase 5: Business Logic Integrity Check** 💼
- Financial calculations with precision validation
- Data consistency rules enforcement
- Business domain rule compliance checking
- Currency conversion accuracy verification

#### **Phase 6: Critical Error Detection** 🚨
- **Data corruption patterns**: Incomplete cleaning, concatenation errors
- **Calculation errors**: Rounding issues, tax mistakes
- **Business rule violations**: Invalid ranges, missing required fields

### **Anti-Hallucination Safeguards**
- **Mathematical precision**: Exact calculations with step-by-step verification
- **Evidence-based reporting**: Only flag issues with clear evidence
- **Ambiguity handling**: Explicit identification of uncertain validations
- **Source reference**: All claims tied to specific data points

## How to Run

### 1. Install Dependencies
```bash
pip install streamlit google-generativeai pandas
```

### 2. Start the Application
```bash
cd shoes_factory
streamlit run shoe_factory_validator.py
```

### 3. Configure API Key
- Enter your Google Gemini API key in the sidebar
- The system will verify the connection

### 4. Upload Files
Upload the three required files:
- **Source Data**: `ocr_source.json` (raw OCR output)
- **Transformation Rules**: `rules.json` (business logic)
- **Target Data**: `transformed_target.json` (processed output)

### 5. Run Validation
- Click "👟 Start Invoice Validation"
- Switch to "Validation Results" tab to see progress
- Review field-by-field validation and business rule checks

### 6. Provide Feedback
- Use the "Human Feedback" tab to rate validation accuracy
- Help improve the AI system with your expert knowledge
- View feedback analytics and trends

## Example Validation Scenarios

The system validates transformations like:

### Currency Conversion
- **Source**: `"$ 1,245.50"` (USD with formatting)  
- **Rule**: `strip_currency -> number -> fx_to_npr`
- **Target**: `165451.5` (NPR numeric)
- **Validation**: Checks conversion rate accuracy

### Date Standardization  
- **Source**: `"12/08/25"` (ambiguous format)
- **Rule**: `parse_date`
- **Target**: `"2025-08-12"` (ISO format)
- **Validation**: Confirms correct interpretation

### Tax Calculations
- **Source**: `"VAT 13%: $161.915"`
- **Rule**: Business tax calculation logic
- **Target**: `21534.7` (NPR)
- **Validation**: Verifies mathematical accuracy

### Data Cleaning
- **Source**: `" INV- 000123 "` (extra spaces, formatting)
- **Rule**: `trim -> collapse_ws -> replace`
- **Target**: `"INV-000123"` (clean format)
- **Validation**: Confirms proper normalization

## File Structure

```
shoes_factory/
├── shoe_factory_validator.py    # Main Streamlit application
├── ocr_source.json              # Sample raw OCR data
├── rules.json                   # Sample transformation rules  
├── transformed_target.json      # Sample processed output
└── feedback_storage/            # Generated feedback data
    └── shoe_factory_feedback.json
```

## Sample Data

The included sample files demonstrate a real invoice processing scenario:

- **Invoice**: EverStep Shoe Factory selling to KTM Sports House
- **Products**: Trekking boots with quantities, prices, taxes
- **Transformations**: Currency conversion (USD→NPR), data cleaning, calculations
- **Business Logic**: Tax calculations, discount applications, total reconciliation

## Output

The validation provides:

1. **Overall Status**: VALID/INVALID/NEEDS_REVIEW
2. **Field-by-Field Analysis**: Each transformation validated individually  
3. **Business Rule Checks**: Compliance with accounting standards
4. **Recommendations**: Specific suggestions for improvements
5. **Scoring**: Numerical validation confidence scores

## Feedback Collection

The system learns from expert feedback:
- **Validation Accuracy**: Rate how well the AI identified issues
- **Business Logic Understanding**: Assess AI's grasp of business rules
- **Recommendation Quality**: Evaluate usefulness of suggestions
- **Continuous Improvement**: Feedback improves future validations

## Technology Stack

- **Frontend**: Streamlit for interactive web interface
- **AI Model**: Google Gemini 2.0 Flash for intelligent validation
- **Data**: JSON-based invoice and transformation data
- **Analytics**: Pandas for data analysis and reporting

## Use Cases

Perfect for:
- 📄 **Invoice Processing Systems**: Validate OCR→Database transformations
- 🏭 **Manufacturing**: Quality check data processing pipelines  
- 💰 **Financial Systems**: Ensure calculation accuracy
- 🔄 **ETL Validation**: Verify extract-transform-load processes
- 📊 **Data Quality**: Automated data transformation auditing

## Benefits

- ⚡ **Fast Validation**: Automated checking vs manual review
- 🎯 **Comprehensive**: Covers business logic, not just data types
- 🧠 **Intelligent**: AI understands context and business rules
- 📈 **Improving**: Gets better with expert feedback
- 🔍 **Detailed**: Field-level analysis with specific recommendations

---

**Built with ❤️ for accurate invoice processing and data quality assurance**
