import streamlit as st
import pandas as pd
import json
import os
import io
import zipfile
import time
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
import google.generativeai as genai

# LangSmith imports for comprehensive LLM monitoring
from langsmith import Client, traceable
from langsmith.run_helpers import trace, get_current_run_tree
import uuid

# Page configuration
st.set_page_config(
    page_title="Shoe Factory Data Validator - LLM Judge",
    page_icon="SF",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #8B4513;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #D2691E;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'validation_completed' not in st.session_state:
    st.session_state.validation_completed = False
if 'validation_logs' not in st.session_state:
    st.session_state.validation_logs = []
if 'feedback_engine' not in st.session_state:
    st.session_state.feedback_engine = None

print("Shoe Factory Data Validator loaded successfully")

# ============================================================================
# STREAMLIT UI: File Upload and Configuration Section
# ============================================================================

st.markdown('<h1 class="main-header">Shoe Factory Data Validator</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Validate invoice processing transformations with AI-powered rule verification</p>', unsafe_allow_html=True)

# Sidebar for configuration
st.sidebar.header("Configuration")

# API Key Configuration
st.sidebar.subheader("🔑 Gemini API Configuration")
gemini_api_key = st.sidebar.text_input(
    "Gemini API Key",
    value="AIzaSyBuT08-ZU4rXltrzORu7quwBmbIHK30m_c", 
    type="password",
    help="Enter your Google Gemini API key"
)

if gemini_api_key:
    genai.configure(api_key=gemini_api_key)
    st.sidebar.success("Gemini API configured")
else:
    st.sidebar.error("Please enter your Gemini API key")
    st.stop()

# LangSmith Configuration
st.sidebar.subheader("📊 LangSmith Monitoring")
enable_langsmith = st.sidebar.checkbox(
    "Enable LangSmith Monitoring",
    value=True,
    help="Enable comprehensive LLM monitoring and analytics"
)

if enable_langsmith:
    langsmith_api_key = st.sidebar.text_input(
        "LangSmith API Key",
        type="password",
        help="Enter your LangSmith API key for monitoring"
    )
    
    langsmith_project = st.sidebar.text_input(
        "LangSmith Project Name",
        value="shoe-factory-validator",
        help="Project name for organizing your traces"
    )
    
    if langsmith_api_key:
        try:
            # Configure LangSmith
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
            os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
            os.environ["LANGCHAIN_PROJECT"] = langsmith_project
            
            # Initialize LangSmith client
            langsmith_client = Client(api_key=langsmith_api_key)
            st.session_state.langsmith_client = langsmith_client
            st.session_state.langsmith_enabled = True
            st.session_state.langsmith_project = langsmith_project
            
            st.sidebar.success("✅ LangSmith monitoring enabled")
            
            # Show project info
            with st.sidebar.expander("📈 Monitoring Info"):
                st.write(f"**Project:** {langsmith_project}")
                st.write("**Features Enabled:**")
                st.write("• LLM call tracing")
                st.write("• Performance monitoring")
                st.write("• Cost tracking")
                st.write("• Error monitoring")
                
        except Exception as e:
            st.sidebar.error(f"❌ LangSmith setup failed: {str(e)}")
            st.session_state.langsmith_enabled = False
    else:
        st.sidebar.warning("⚠️ Enter LangSmith API key to enable monitoring")
        st.session_state.langsmith_enabled = False
else:
    st.session_state.langsmith_enabled = False

# Project configuration
project_name = st.sidebar.text_input("Project Name", value="Shoe_Factory_Invoice_Validator")

# Main content area with tabs
# Create simplified tabs
tab1, tab2, tab3, tab4 = st.tabs(["Upload Files", "Validation Results", "Feedback Dashboard", "Download Results"])

with tab1:
    st.markdown('<h2 class="section-header"> Invoice Processing Files</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Required Files")
        
        # Source data upload (OCR output)
        source_file = st.file_uploader(
            "Upload Source Data JSON (ocr_source.json)",
            type=['json'],
            help="Upload the OCR extracted invoice data"
        )
        
        # Transformation rules upload
        rules_file = st.file_uploader(
            "Upload Transformation Rules JSON (rules.json)",
            type=['json'],
            help="Upload the data transformation rules and mappings"
        )
        
        # Target data upload (processed output)
        target_file = st.file_uploader(
            "Upload Target Data JSON (transformed_target.json)",
            type=['json'],
            help="Upload the final processed invoice data"
        )
    
    with col2:
        st.subheader("Invoice Processing Overview")
        
        st.info("""
        **Validation Process:**
        1. **Source Data**: Raw OCR output from invoice scanning
        2. **Transformation Rules**: Business logic and data cleaning rules
        3. **Target Data**: Final processed and cleaned invoice data
        4. **Validation**: AI verifies if transformations were applied correctly
        """)
        
        st.warning("""
        **What We Validate:**
        - Data type conversions (currency, dates, numbers)
        - Business rule applications (discounts, taxes, totals)
        - Data cleaning and normalization
        - Field mappings and transformations
        """)

# Process uploaded files
source_data = None
transformation_rules = None
target_data = None

if source_file and rules_file and target_file:
    try:
        # Load source data (OCR output)
        source_content = source_file.read().decode('utf-8')
        source_data = json.loads(source_content)
        
        # Load transformation rules
        rules_content = rules_file.read().decode('utf-8')
        transformation_rules = json.loads(rules_content)
        
        # Load target data (processed output)
        target_content = target_file.read().decode('utf-8')
        target_data = json.loads(target_content)
        
        st.success(f"""
        **Files loaded successfully!**
        - Source records: {len(source_data) if isinstance(source_data, list) else 'N/A'} | Fields in first record: {len(source_data[0]) if isinstance(source_data, list) and len(source_data) > 0 else 'N/A'}
        - Transformation rules: {len(transformation_rules.get('header_mapping', []))} header mappings
        - Target records: {len(target_data) if isinstance(target_data, list) else 'N/A'} | Fields in first record: {len(target_data[0]) if isinstance(target_data, list) and len(target_data) > 0 else 'N/A'}
        """)
        
        # Store in session state
        st.session_state.source_data = source_data
        st.session_state.transformation_rules = transformation_rules
        st.session_state.target_data = target_data
        st.session_state.project_name = project_name
        
    except json.JSONDecodeError as e:
        st.error(f"**JSON parsing error:** {str(e)}")
        st.stop()
    except Exception as e:
        st.error(f"**File processing error:** {str(e)}")
        st.stop()
        
else:
    st.warning("Please upload all required files (Source Data, Transformation Rules, Target Data) to proceed.")
    st.stop()

# ============================================================================
# VALIDATION TRIGGER AND PROGRESS
# ============================================================================

with tab1:
    st.markdown("---")
    st.subheader("Start Validation")
    
    # Info about validation approach
    st.info("**Comprehensive Validation Mode**: Always performs thorough, accurate validation with full Chain-of-Thoughts analysis for maximum confidence.")
    
    # Validation settings
    col1, col2 = st.columns(2)
    
    with col1:
        enable_debug = st.checkbox(
            "Enable debug mode", 
            value=True,
            help="Show detailed LLM response information"
        )
    
    with col2:
        enable_feedback = st.checkbox(
            "Enable feedback collection",
            value=True,
            help="Collect feedback for continuous improvement"
        )
    
    # Validation button
    if st.button("Start Invoice Validation", type="primary", use_container_width=True):
        if not all([source_data, transformation_rules, target_data]):
            st.error("Please upload all required files first.")
        else:
            # Store validation settings (always use Comprehensive validation)
            st.session_state.enable_debug = enable_debug
            st.session_state.validation_depth = "Comprehensive"
            st.session_state.enable_feedback = enable_feedback
            
            # Initialize progress tracking
            st.session_state.validation_in_progress = True
            st.session_state.validation_completed = False
            
            # Show progress message
            st.info("**Validation started!** Please switch to the 'Validation Results' tab to see progress.")
            
            # Rerun to update the UI
            st.rerun()

# Display data preview if loaded
if source_data and transformation_rules and target_data:
    st.markdown("---")
    st.subheader("Data Preview")
    
    preview_col1, preview_col2, preview_col3 = st.columns(3)
    
    with preview_col1:
        st.write("**Source Data Sample:**")
        if isinstance(source_data, list) and len(source_data) > 0:
            # Show first record with truncated values
            first_record = source_data[0]
            sample_source = {k: str(v)[:50] + "..." if len(str(v)) > 50 else v for k, v in list(first_record.items())[:3]}
            st.json(sample_source)
            st.caption(f"Showing first record (total: {len(source_data)} records)")
        elif isinstance(source_data, dict):
            # Handle dictionary case
            sample_source = {k: str(v)[:50] + "..." if len(str(v)) > 50 else v for k, v in list(source_data.items())[:3]}
            st.json(sample_source)
        else:
            st.write("No valid source data structure found")
    
    with preview_col2:
        st.write("**Transformation Rules Sample:**")
        sample_rules = {
            "functions": transformation_rules.get("functions", [])[:3],
            "header_mappings": len(transformation_rules.get("header_mapping", []))
        }
        st.json(sample_rules)
    
    with preview_col3:
        st.write("**Target Data Sample:**")
        if isinstance(target_data, list) and len(target_data) > 0:
            # Show first record with limited fields for brevity
            first_record = target_data[0]
            sample_target = {k: v for k, v in list(first_record.items())[:3]}
            st.json(sample_target)
            st.caption(f"Showing first record (total: {len(target_data)} records)")
        elif isinstance(target_data, dict):
            # Handle dictionary case
            sample_target = {k: v for k, v in list(target_data.items())[:3]}
            st.json(sample_target)
        else:
            st.write("No valid target data structure found")


def create_shoe_factory_validation_prompt():
    """Create comprehensive validation prompt that validates ALL target fields"""
    return """You are a senior data validation expert. Execute COMPREHENSIVE validation of ALL fields in the target record against source data and transformation rules.

<MANDATORY_COMPLETE_FIELD_VALIDATION>

**CRITICAL REQUIREMENT: You MUST validate EVERY SINGLE field present in the target record. Do not skip any field.**

**COMPREHENSIVE FIELD ENUMERATION TO VALIDATE:**

**TOP-LEVEL FIELDS:**
- invoice_id (from invoice_id_raw + transformations)
- invoice_date (from invoice_date_raw + parse_date)  
- due_date (from due_date_raw + parse_date)
- warehouse_code (from seller_raw.warehouse_code + clean)
- currency (from currency_raw + validation)
- subtotal_npr (from subtotal_raw + currency conversion)
- header_discount_npr (from discount_raw + calculation)
- tax_npr (from tax_raw + calculation) 
- shipping_npr (from shipping_raw + conversion)
- total_npr (calculated total)
- calc_total_npr (calculated verification field)
- reconciliation_flag (validation result)

**CUSTOMER NESTED OBJECT - ALL SUBFIELDS:**
- customer.customer_code (from customer_raw.crm_id + clean)
- customer.customer_name (from customer_raw.name + clean text)
- customer.email (from customer_raw.email + email_fix)
- customer.phone (from customer_raw.phone + phone_norm)
- customer.billing_address (from customer_raw.billing_address + clean)
- customer.shipping_address (from customer_raw.shipping_address + clean)

</MANDATORY_COMPLETE_FIELD_VALIDATION>

<CHAIN_OF_THOUGHTS_VALIDATION_METHODOLOGY>

**STEP 1: COMPLETE FIELD ENUMERATION**
List ALL fields present in the target record including:
- All top-level fields
- All nested fields (customer.*)
- All calculated fields
- All derived fields

IMPORTANT: Count ALL fields including nested ones. Expected total: 19 fields
(invoice_id, invoice_date, due_date, customer, customer.customer_code, customer.customer_name, 
customer.email, customer.phone, customer.billing_address, customer.shipping_address, 
warehouse_code, currency, subtotal_npr, header_discount_npr, tax_npr, shipping_npr, 
total_npr, calc_total_npr, reconciliation_flag)

**STEP 2: SOURCE-TO-TARGET MAPPING FOR EACH FIELD**
For EVERY field in target:
1. Identify corresponding source field
2. Identify transformation rule(s) 
3. Calculate expected result step-by-step
4. Compare with actual target value
5. Flag any discrepancies

**STEP 3: FIELD-SPECIFIC VALIDATION CHAINS**

**HEADER FIELDS:**
- **invoice_id**: invoice_id_raw → trim + collapse_ws + replace → Clean format
- **invoice_date**: invoice_date_raw → trim + parse_date → YYYY-MM-DD
- **due_date**: due_date_raw → trim + parse_date → YYYY-MM-DD  
- **warehouse_code**: seller_raw.warehouse_code → trim + clean → WH-XXX-XX format
- **currency**: currency_raw → trim + validate → ISO currency code

**CUSTOMER FIELDS (ALL SUBFIELDS):**
- **customer_code**: customer_raw.crm_id → trim + collapse_ws → CUST-XXXXX
- **customer_name**: customer_raw.name → trim + clean text → Remove artifacts like "@"
- **email**: customer_raw.email → trim + email_fix → Valid email format
- **phone**: customer_raw.phone → trim + phone_norm → Normalized phone
- **billing_address**: customer_raw.billing_address → trim + clean → Clean address
- **shipping_address**: customer_raw.shipping_address → trim + clean → Clean address

**FINANCIAL FIELDS (ALL AMOUNTS):**
- **subtotal_npr**: subtotal_raw → strip_currency + fx_to_npr(133.0) + number → USD × 133.0
- **header_discount_npr**: discount_raw → pct_to_decimal + apply to subtotal → % × subtotal
- **tax_npr**: tax_raw → extract % + apply to subtotal → tax_rate × subtotal  
- **shipping_npr**: shipping_raw → number + fx_to_npr → Converted amount
- **total_npr**: Calculate: subtotal_npr - header_discount_npr + tax_npr + shipping_npr
- **calc_total_npr**: Should EXACTLY match total_npr (detect truncation!)

**VALIDATION FIELDS:**
- **reconciliation_flag**: Business logic validation result

**STEP 4: COMPREHENSIVE ERROR DETECTION**

**Data Corruption Patterns:**
- Text artifacts: "@jijashshrestha!", incomplete cleaning
- Number truncation: "181" vs "181617.18"
- Currency errors: "UD" vs "USD"
- Format issues: Date, phone, email formatting

**Mathematical Validation:**
- Currency conversion accuracy (USD × 140.0)
- Tax calculation precision
- Discount application correctness
- Total arithmetic verification

**STEP 5: COMPLETE CORRECTION GENERATION**

Generate corrected_record with ALL fields:
- Include every field from original target
- For invalid fields: provide corrected value
- For valid fields: keep original value
- Maintain exact JSON structure

</CHAIN_OF_THOUGHTS_VALIDATION_METHODOLOGY>

**RESPONSE FORMAT - VALIDATE ALL FIELDS:**
{
  "validation_summary": {
    "overall_status": "VALID|INVALID|CRITICAL_ISSUES",
    "total_fields_validated": 19,
    "critical_errors": 0,
    "warnings": 0,
    "data_quality_score": 0.0,
    "overall_confidence": 0.0
  },
  "detailed_field_analysis": [
    {
      "field_name": "invoice_id",
      "source_value": "source_value",
      "transformation_applied": ["trim", "collapse_ws"],
      "expected_result": "expected_value",
      "actual_result": "actual_value",
      "validation_status": "VALID|INVALID",
      "error_details": "explanation_if_invalid",
      "corrected_value": "corrected_value_if_needed"
    }
  ],
  "corrected_record": {
    "invoice_id": "value",
    "invoice_date": "value", 
    "due_date": "value",
    "customer": {
      "customer_code": "value",
      "customer_name": "value",
      "email": "value",
      "phone": "value",
      "billing_address": "value",
      "shipping_address": "value"
    },
    "warehouse_code": "value",
    "currency": "value",
    "subtotal_npr": 0.0,
    "header_discount_npr": 0.0,
    "tax_npr": 0.0,
    "shipping_npr": 0.0,
    "total_npr": 0.0,
    "calc_total_npr": 0.0,
    "reconciliation_flag": "value"
  }
}

**CRITICAL VALIDATION REQUIREMENTS:**
1. Validate ALL fields in target record (no exceptions)
2. Include ALL nested fields (customer.*)
3. Validate ALL financial calculations mathematically
4. Generate complete corrected_record with ALL fields
5. Report detailed analysis for EVERY field
6. Only return valid JSON, no extra text

**DO NOT SKIP ANY FIELDS - COMPREHENSIVE VALIDATION REQUIRED**"""

@traceable(name="chain_of_thoughts_validation")
def execute_chain_of_thoughts_validation(source_data, transformation_rules, target_data, progress_callback=None, status_callback=None):
    """Execute enhanced chain-of-thoughts validation with individual record processing and real-time progress"""
    
    # Log to LangSmith
    if st.session_state.get('langsmith_enabled', False):
        with trace(name="validation_initialization", inputs={
            "source_records": len(source_data),
            "target_records": len(target_data),
            "transformation_rules": len(transformation_rules.get('header_mapping', [])),
            "validation_type": "comprehensive_chain_of_thoughts"
        }):
            print(f"📊 LangSmith: Logging validation initialization")
    
    print(f"🧠 Starting Chain-of-Thoughts Validation")
    print(f"📊 Analyzing {len(target_data)} target records individually with comprehensive rule validation")
    
    # Initialize results containers
    all_validation_logs = []
    corrected_data = []
    total_records = len(target_data)
    
    # Initialize LangSmith trace counter
    if 'langsmith_traces' not in st.session_state:
        st.session_state.langsmith_traces = 0
    
    # Get feedback context once for all validations
    feedback_context = get_feedback_context()
    if feedback_context:
        print(f"📚 Including feedback context for improved validation")
    
    # Validate each target record individually
    for record_idx, target_record in enumerate(target_data):
        # Update progress
        if status_callback:
            status_callback(f"🔍 Validating record {record_idx + 1}/{total_records}")
        if progress_callback:
            base_progress = 25  # Starting progress from tab2 execution
            validation_progress = int(base_progress + (50 * record_idx / total_records))  # 25-75% range
            progress_callback(validation_progress)
        
        print(f"🔍 Validating record {record_idx + 1}/{total_records}")
        
        # Get corresponding source record if available
        source_record = source_data[record_idx] if record_idx < len(source_data) else {}
        
        # Create validation context for this specific record
        record_context = {
            "source_data": [source_record],  # Convert to array for API compatibility
            "target_data": [target_record],  # Convert to array for API compatibility
            "transformation_rules": transformation_rules,
            "record_index": record_idx,
            "feedback_context": feedback_context
        }
        
        # Execute validation for this record
        prompt = create_shoe_factory_validation_prompt()
        
        # Enhanced context with comprehensive field validation requirements
        enhanced_context = {
            **record_context,
            "validation_instructions": {
                "require_step_by_step_analysis": True,
                "validate_all_target_fields": True,
                "include_nested_fields": True,
                "detect_data_corruption": True,
                "validate_business_calculations": True,
                "check_transformation_completeness": True,
                "anti_hallucination_mode": True,
                "use_feedback_learning": bool(feedback_context),
                "focus_on_single_record": True,
                "comprehensive_field_enumeration": True
            },
            "field_validation_requirements": {
                "mandatory_fields_to_validate": [
                    "invoice_id", "invoice_date", "due_date", "warehouse_code", 
                    "currency", "subtotal_npr", "header_discount_npr", "tax_npr", 
                    "shipping_npr", "total_npr", "calc_total_npr", "reconciliation_flag",
                    "customer.customer_code", "customer.customer_name", "customer.email",
                    "customer.phone", "customer.billing_address", "customer.shipping_address"
                ],
                "validation_scope": "ALL_FIELDS_MANDATORY",
                "nested_object_handling": "FLATTEN_AND_VALIDATE",
                "correction_completeness": "INCLUDE_ALL_FIELDS_IN_CORRECTED_RECORD"
            }
        }
        
        llm_response = call_gemini_api(prompt, enhanced_context)
        
        # Increment LangSmith trace counter
        if st.session_state.get('langsmith_enabled', False):
            st.session_state.langsmith_traces += 3  # Roughly 3 traces per validation call
        
        if llm_response:
            try:
                # Parse validation response for this record
                print(f"📝 Parsing LLM response for record {record_idx + 1}")
                record_validation = parse_enhanced_validation_response(llm_response)
                
                # Store raw response for detailed logging
                if record_validation:
                    record_validation['raw_llm_response'] = llm_response
                
                # Validate the parsed response
                if not record_validation or not isinstance(record_validation, dict):
                    print(f"⚠️ Invalid response format for record {record_idx}, using fallback")
                    record_validation = {"overall_status": "INVALID_RESPONSE", "overall_score": 5.0, "raw_llm_response": llm_response}
                
                # Extract corrected record with enhanced fallback logic
                corrected_record = target_record  # Default to original
                
                # Try to get corrected record from LLM response
                if 'corrected_record' in record_validation:
                    llm_corrected = record_validation['corrected_record']
                    if llm_corrected and isinstance(llm_corrected, dict) and len(llm_corrected) > 1:
                        # LLM provided a valid corrected record
                        corrected_record = llm_corrected
                        print(f"✅ Using LLM corrected record for record {record_idx + 1}")
                    else:
                        print(f"⚠️ Invalid corrected record from LLM, trying field-level corrections")
                
                # If no corrected record, try to build from field analysis
                if corrected_record == target_record:
                    field_analysis = record_validation.get('detailed_field_analysis', [])
                    if field_analysis:
                        corrected_record = target_record.copy()
                        corrections_made = 0
                        for field_info in field_analysis:
                            field_name = field_info.get('field_name', '')
                            if field_name and field_info.get('validation_status') == 'INVALID':
                                corrected_value = field_info.get('corrected_value')
                                if corrected_value is not None:
                                    corrected_record[field_name] = corrected_value
                                    corrections_made += 1
                        
                        if corrections_made > 0:
                            print(f"✅ Built corrected record from field analysis: {corrections_made} corrections")
                
                corrected_data.append(corrected_record)
                
                # Simple logging for corrections with field count verification
                if corrected_record != target_record:
                    changes = sum(1 for key in target_record if key in corrected_record and target_record[key] != corrected_record[key])
                    total_fields = count_all_fields_in_record(target_record)
                    print(f"✅ Applied {changes} corrections to record {record_idx + 1} (validated {total_fields} total fields)")
                else:
                    total_fields = count_all_fields_in_record(target_record)
                    print(f"📝 No corrections needed for record {record_idx + 1} (validated {total_fields} total fields)")
                
                # Verify validation completeness
                validation_summary = record_validation.get('validation_summary', {})
                fields_validated = validation_summary.get('total_fields_validated', 0)
                expected_fields = count_all_fields_in_record(target_record)
                
                if fields_validated < expected_fields:
                    print(f"⚠️ WARNING: Only {fields_validated}/{expected_fields} fields validated - incomplete validation!")
                    
                    # Debug: Show which fields were validated
                    detailed_analysis = record_validation.get('detailed_field_analysis', {})
                    validated_fields = set()
                    for field_name, analysis in detailed_analysis.items():
                        if analysis.get('validation_status') in ['VALID', 'CORRECTED', 'WARNING']:
                            validated_fields.add(field_name)
                    
                    # Get all expected fields
                    all_fields = extract_all_fields_from_record(target_record)
                    missing_fields = set(all_fields) - validated_fields
                    
                    if missing_fields:
                        print(f"🔍 Missing validation for fields: {', '.join(sorted(missing_fields))}")
                else:
                    print(f"✅ Complete validation: {fields_validated}/{expected_fields} fields validated")
                
                # Extract validation logs for this record
                record_logs = record_validation.get('validation_logs', [])
                
                # Enhanced log creation with detailed corrections and reasoning
                detailed_log = {
                    'record_index': record_idx,
                    'validation_status': record_validation.get('validation_summary', {}).get('overall_status', 'COMPLETED'),
                    'validation_score': record_validation.get('validation_summary', {}).get('overall_confidence', 8.0),
                    'total_fields_validated': record_validation.get('validation_summary', {}).get('total_fields_validated', 0),
                    'data_quality_score': record_validation.get('validation_summary', {}).get('data_quality_score', 0.0),
                    'business_logic_score': record_validation.get('validation_summary', {}).get('business_logic_score', 0.0),
                    'issues_found': [],
                    'recommendations': [],
                    'corrections_made': [],
                    'field_analysis': [],
                    'chain_of_thoughts': {},
                    'raw_llm_response': record_validation.get('raw_llm_response', None)
                }
                
                # Extract detailed field analysis
                detailed_field_analysis = record_validation.get('detailed_field_analysis', [])
                if detailed_field_analysis:
                    for field_data in detailed_field_analysis:
                        field_info = {
                            'field_name': field_data.get('field_name', 'unknown'),
                            'source_value': field_data.get('source_value', 'N/A'),
                            'expected_result': field_data.get('expected_result', 'N/A'),
                            'actual_result': field_data.get('actual_result', 'N/A'),
                            'validation_status': field_data.get('validation_status', 'UNKNOWN'),
                            'transformation_applied': field_data.get('transformation_applied', []),
                            'error_details': field_data.get('error_details', None),
                            'corrected_value': field_data.get('corrected_value', None)
                        }
                        detailed_log['field_analysis'].append(field_info)
                        
                        # If field was corrected, add to corrections
                        if field_data.get('corrected_value') and field_data.get('actual_result') != field_data.get('corrected_value'):
                            detailed_log['corrections_made'].append({
                                'field': field_data.get('field_name'),
                                'original_value': field_data.get('actual_result'),
                                'corrected_value': field_data.get('corrected_value'),
                                'reason': field_data.get('error_details', 'Validation correction'),
                                'transformation_chain': field_data.get('transformation_applied', [])
                            })
                        
                        # Extract issues for this field
                        if field_data.get('validation_status') in ['INVALID', 'CRITICAL', 'WARNING']:
                            detailed_log['issues_found'].append({
                                'field': field_data.get('field_name'),
                                'issue_type': field_data.get('validation_status'),
                                'description': field_data.get('error_details', 'Validation issue detected'),
                                'severity': 'HIGH' if field_data.get('validation_status') == 'CRITICAL' else 'MEDIUM' if field_data.get('validation_status') == 'INVALID' else 'LOW'
                            })
                
                # Extract business rule validations
                business_rules = record_validation.get('business_rule_validations', [])
                for rule in business_rules:
                    if rule.get('status') != 'VALID':
                        detailed_log['issues_found'].append({
                            'rule_name': rule.get('rule_name', 'Unknown Rule'),
                            'issue_type': 'BUSINESS_RULE_VIOLATION',
                            'description': rule.get('details', 'Business rule validation failed'),
                            'severity': 'HIGH',
                            'financial_impact': rule.get('financial_impact', 0)
                        })
                
                # Extract critical recommendations
                critical_recommendations = record_validation.get('critical_recommendations', [])
                for rec in critical_recommendations:
                    detailed_log['recommendations'].append({
                        'priority': rec.get('priority', 'MEDIUM'),
                        'category': rec.get('category', 'general'),
                        'issue': rec.get('issue', 'No issue specified'),
                        'recommendation': rec.get('recommendation', 'No recommendation provided'),
                        'impact_if_not_fixed': rec.get('impact_if_not_fixed', 'Unknown impact')
                    })
                
                # Extract chain-of-thoughts analysis if available
                if 'chain_of_thoughts_analysis' in record_validation:
                    detailed_log['chain_of_thoughts'] = record_validation['chain_of_thoughts_analysis']
                
                # Add any existing record logs
                for log in record_logs:
                    log['record_index'] = record_idx
                    all_validation_logs.append(log)
                
                # Add the comprehensive detailed log
                all_validation_logs.append(detailed_log)
                
            except json.JSONDecodeError as json_error:
                print(f"⚠️ JSON parsing error for record {record_idx + 1}: {json_error}")
                print("🔄 Using fallback validation result")
                # Use fallback validation result for JSON errors
                record_validation = create_fallback_validation_result(f"JSON parsing error: {str(json_error)}")
                corrected_data.append(target_record)
                all_validation_logs.append({
                    'record_index': record_idx,
                    'validation_status': 'JSON_ERROR',
                    'validation_score': 2.0,  # Low score but not zero (indicates LLM responded but format was wrong)
                    'error': f'LLM response could not be parsed as JSON: {str(json_error)}',
                    'note': 'The AI provided a response but the format was invalid. Record kept unchanged.'
                })
            except Exception as e:
                print(f"❌ Validation failed for record {record_idx + 1}: {e}")
                # Use original record if validation fails
                corrected_data.append(target_record)
                all_validation_logs.append({
                    'record_index': record_idx,
                    'validation_status': 'ERROR',
                    'validation_score': 0.0,
                    'error': str(e)
                })
        else:
            # No LLM response - use original record
            corrected_data.append(target_record)
            all_validation_logs.append({
                'record_index': record_idx,
                'validation_status': 'NO_RESPONSE',
                'validation_score': 0.0,
                'error': 'No LLM response received'
            })
    
    # Compile final validation result
    validation_result = {
        'corrected_data': corrected_data,
        'validation_logs': all_validation_logs,
        'validation_summary': {
            'total_records_processed': len(target_data),
            'total_corrections_made': sum(1 for i, orig in enumerate(target_data) if orig != corrected_data[i]),
            'average_validation_score': sum(log.get('validation_score', 0) for log in all_validation_logs) / len(all_validation_logs) if all_validation_logs else 0,
            'total_issues_found': sum(len(log.get('issues_found', [])) for log in all_validation_logs)
        },
        'metadata': {
            'validation_timestamp': datetime.now().isoformat(),
            'validation_type': 'enhanced_chain_of_thoughts_individual',
            'llm_model': 'gemini-2.0-flash',
            'validation_methodology': 'forensic_analysis_per_record',
            'anti_hallucination_enabled': True,
            'feedback_learning_enabled': bool(feedback_context),
            'feedback_entries_used': len(feedback_context.get('previous_expert_insights', {}).get('expert_corrections_examples', [])) if feedback_context else 0,
            'source_records_analyzed': len(source_data),
            'target_records_processed': len(target_data),
            'transformation_rules_processed': count_transformation_rules(transformation_rules)
        }
    }
    
    return validation_result

def get_feedback_context():
    """Get relevant feedback context for validation improvement from persistent storage"""
    
    try:
        # Access feedback engine from session state
        if 'shoe_factory_feedback_engine' in st.session_state:
            feedback_engine = st.session_state.shoe_factory_feedback_engine
            
            # Force refresh feedback context to ensure it's up-to-date
            feedback_engine._load_feedback_context()
            
            # Get structured feedback context for LLM
            llm_feedback_context = feedback_engine.get_feedback_context_for_llm()
            
            if llm_feedback_context:
                print(f"📚 Retrieved feedback context from persistent storage:")
                print(f"  - Data corruption patterns: {len(llm_feedback_context['previous_expert_insights']['data_corruption_patterns'])}")
                print(f"  - Business clarifications: {len(llm_feedback_context['previous_expert_insights']['business_rule_clarifications'])}")
                print(f"  - Validation improvements: {len(llm_feedback_context['previous_expert_insights']['validation_methodology_improvements'])}")
                print(f"  - Expert corrections: {len(llm_feedback_context['previous_expert_insights']['expert_corrections_examples'])}")
                print(f"  - Learning confidence: {llm_feedback_context['learning_metadata']['learning_confidence']:.2f}")
                
                # Add detailed pattern debugging
                if llm_feedback_context['previous_expert_insights']['data_corruption_patterns']:
                    print("🔍 Found data corruption patterns:")
                    for i, pattern in enumerate(llm_feedback_context['previous_expert_insights']['data_corruption_patterns']):
                        print(f"  Pattern {i+1}: {pattern}")
                
                if llm_feedback_context['previous_expert_insights']['expert_corrections_examples']:
                    print("🔧 Found expert correction examples:")
                    for i, correction in enumerate(llm_feedback_context['previous_expert_insights']['expert_corrections_examples']):
                        print(f"  Correction {i+1}: {correction}")
                
                return llm_feedback_context
        
        print("🆕 No feedback context available - running baseline validation")
        return None
        
    except Exception as e:
        print(f"⚠️ Could not load feedback context: {e}")
        return None

def generate_feedback_insights(feedback_entries):
    """Generate insights from previous feedback to improve validation"""
    
    insights = {
        'common_patterns': [],
        'validation_improvements': [],
        'data_corruption_patterns': [],
        'business_rule_clarifications': []
    }
    
    for feedback in feedback_entries:
        # Extract common patterns from corrections
        corrections = feedback.get('corrections', [])
        for correction in corrections:
            field_name = correction.get('field_name', '')
            issue_type = correction.get('issue_type', '')
            correction_note = correction.get('correction_note', '')
            
            if issue_type == 'data_corruption':
                insights['data_corruption_patterns'].append({
                    'field': field_name,
                    'pattern': correction_note
                })
            elif issue_type == 'business_rule':
                insights['business_rule_clarifications'].append({
                    'field': field_name,
                    'clarification': correction_note
                })
            elif issue_type == 'validation_accuracy':
                insights['validation_improvements'].append({
                    'field': field_name,
                    'improvement': correction_note
                })
        
        # Extract patterns from expert comments
        expert_comments = feedback.get('expert_comments', '')
        if expert_comments:
            if 'concatenation' in expert_comments.lower():
                insights['common_patterns'].append('Concatenation issues frequently missed')
            if 'cleaning' in expert_comments.lower():
                insights['common_patterns'].append('Incomplete cleaning detection needed')
            if 'calculation' in expert_comments.lower():
                insights['common_patterns'].append('Mathematical precision requires improvement')
    
    # Remove duplicates
    for key in insights:
        if isinstance(insights[key], list):
            insights[key] = list({str(item): item for item in insights[key]}.values())
    
    return insights

def prepare_enhanced_validation_context(source_data, transformation_rules, target_data):
    """Prepare comprehensive context for enhanced validation with complete field enumeration"""
    
    context = {
        "source_data": source_data,
        "transformation_rules": transformation_rules,
        "target_data": target_data,
        "validation_type": "comprehensive_field_validation"
    }
    
    # Add complete field enumeration for target schema
    if target_data and len(target_data) > 0:
        sample_record = target_data[0]
        context["target_schema_fields"] = extract_all_fields_from_record(sample_record)
    
    # Add source data quality analysis
    context["source_analysis"] = analyze_source_data_quality(source_data)
    
    # Add transformation rule mapping
    context["rule_mapping"] = map_transformation_rules(transformation_rules)
    
    # Add expected calculations
    context["expected_calculations"] = calculate_expected_values(source_data, transformation_rules)
    
    # Add field validation requirements
    context["validation_requirements"] = {
        "validate_all_fields": True,
        "include_nested_fields": True,
        "mathematical_precision": True,
        "detect_data_corruption": True,
        "generate_complete_corrections": True
    }
    
    return context

def extract_all_fields_from_record(record, prefix=""):
    """Extract all field paths from a record including nested fields"""
    
    field_paths = []
    
    for key, value in record.items():
        current_path = f"{prefix}.{key}" if prefix else key
        field_paths.append(current_path)
        
        # Handle nested objects
        if isinstance(value, dict):
            nested_fields = extract_all_fields_from_record(value, current_path)
            field_paths.extend(nested_fields)
        # Handle arrays of objects
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
            array_fields = extract_all_fields_from_record(value[0], f"{current_path}[0]")
            field_paths.extend(array_fields)
    
    return field_paths

def count_all_fields_in_record(record, prefix=""):
    """Count all fields in a record including nested fields"""
    
    field_count = 0
    
    for key, value in record.items():
        field_count += 1  # Count this field
        
        # Handle nested objects
        if isinstance(value, dict):
            field_count += count_all_fields_in_record(value, f"{prefix}.{key}" if prefix else key)
        # Handle arrays of objects
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
            field_count += count_all_fields_in_record(value[0], f"{prefix}.{key}[0]" if prefix else f"{key}[0]")
    
    return field_count

def prepare_validation_context(source_data, transformation_rules, target_data):
    """Prepare context for LLM validation"""
    
    context = {}
    
    # Add source data analysis
    context["source_analysis"] = analyze_source_data_quality(source_data)
    
    # Add transformation rule mapping
    context["rule_mapping"] = map_transformation_rules(transformation_rules)
    
    # Add expected calculations
    context["expected_calculations"] = calculate_expected_values(source_data, transformation_rules)
    
    return context

def analyze_source_data_quality(source_data):
    """Analyze source data for common OCR and quality issues"""
    
    quality_issues = []
    
    for i, record in enumerate(source_data):
        record_issues = []
        
        # Check for common OCR artifacts
        for field, value in record.items():
            if isinstance(value, str):
                # Check for extra whitespace
                if value != value.strip():
                    record_issues.append(f"Field '{field}' has leading/trailing whitespace")
                
                # Check for unusual characters
                unusual_chars = [char for char in value if ord(char) > 127]
                if unusual_chars:
                    record_issues.append(f"Field '{field}' contains unusual characters: {unusual_chars}")
                
                # Check for inconsistent formatting
                if '@' in value and '!' in value:
                    record_issues.append(f"Field '{field}' may have concatenation artifacts")
        
        if record_issues:
            quality_issues.append({
                "record_index": i,
                "issues": record_issues
            })
    
    return quality_issues

def map_transformation_rules(transformation_rules):
    """Create detailed mapping of transformation rules for validation"""
    
    rule_mapping = {}
    
    # Map header transformations
    if "header_mapping" in transformation_rules:
        for rule in transformation_rules["header_mapping"]:
            rule_mapping[rule["target"]] = {
                "source": rule["source"],
                "transformations": rule["transform"],
                "type": "header_field"
            }
    
    # Map amount transformations
    if "amounts_mapping" in transformation_rules:
        for rule in transformation_rules["amounts_mapping"]:
            rule_mapping[rule["target"]] = {
                "source": rule["source"],
                "transformations": rule["transform"],
                "type": "amount_field"
            }
    
    return rule_mapping

def calculate_expected_values(source_data, transformation_rules):
    """Pre-calculate expected values for mathematical validation"""
    
    expected_values = []
    
    for record in source_data:
        expected_record = {}
        
        # Get exchange rate for currency conversion
        fx_rate = transformation_rules.get("global", {}).get("fx_rates", {}).get("USD->NPR", 133.0)
        
        # Calculate expected currency conversions
        if "subtotal_raw" in record:
            subtotal_str = record["subtotal_raw"]
            if "$" in subtotal_str:
                # Extract numeric value and convert to NPR
                numeric_value = float(subtotal_str.replace("$", "").replace(",", "").strip())
                expected_record["subtotal_npr"] = numeric_value * fx_rate
        
        # Calculate expected tax amounts
        if "tax_raw" in record:
            tax_str = record["tax_raw"]
            # Extract numeric portion for tax amount calculation
            # This would be more sophisticated in real implementation
        
        expected_values.append(expected_record)
    
    return expected_values

def fix_common_json_issues(json_string):
    """Enhanced JSON formatting issue fixes"""
    
    # Remove trailing commas before closing braces/brackets (most common issue)
    json_string = re.sub(r',(\s*[}\]])', r'\1', json_string)
    
    # Fix trailing commas in arrays
    json_string = re.sub(r',(\s*\])', r'\1', json_string)
    
    # Fix trailing commas in objects  
    json_string = re.sub(r',(\s*\})', r'\1', json_string)
    
    # Fix multiple consecutive commas
    json_string = re.sub(r',\s*,', r',', json_string)
    
    # Fix missing quotes around field names
    json_string = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_string)
    
    # Fix single quotes to double quotes
    json_string = json_string.replace("'", '"')
    
    # Fix escaped unicode in strings that might break JSON
    json_string = json_string.replace('\\u2014', '—')
    
    # Fix common escaping issues
    json_string = re.sub(r'\\n', ' ', json_string)  # Replace literal \n with space
    json_string = re.sub(r'\\t', ' ', json_string)  # Replace literal \t with space
    
    return json_string

def attempt_json_repair(json_string):
    """Enhanced JSON repair with more robust error handling"""
    
    try:
        # Apply basic fixes first
        repaired = fix_common_json_issues(json_string)
        
        # Try to find the main JSON object boundaries
        first_brace = repaired.find('{')
        if first_brace == -1:
            return json_string  # No JSON object found
            
        # Find the matching closing brace
        brace_count = 0
        start_pos = first_brace
        end_pos = -1
        
        for i in range(first_brace, len(repaired)):
            char = repaired[i]
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_pos = i
                    break
        
        # Extract the JSON object
        if end_pos > start_pos:
            repaired = repaired[start_pos:end_pos + 1]
        
        # Balance braces if needed
        open_braces = repaired.count('{')
        close_braces = repaired.count('}')
        
        if open_braces > close_braces:
            repaired += '}' * (open_braces - close_braces)
        
        # Balance brackets if needed
        open_brackets = repaired.count('[')
        close_brackets = repaired.count(']')
        
        if open_brackets > close_brackets:
            repaired += ']' * (open_brackets - close_brackets)
        
        # Try one more trailing comma fix after balancing
        repaired = re.sub(r',(\s*[}\]])', r'\1', repaired)
        
        return repaired
        
    except Exception as e:
        print(f"⚠️ JSON repair attempt failed: {e}")
        return json_string

def parse_enhanced_validation_response(llm_response):
    """Enhanced parsing with multiple fallback strategies"""
    
    clean_response = llm_response.strip()
    
    # Handle various response formats
    if "```json" in clean_response:
        start = clean_response.find("```json") + 7
        end = clean_response.find("```", start)
        clean_response = clean_response[start:end].strip()
    elif "```" in clean_response:
        start = clean_response.find("```") + 3
        end = clean_response.find("```", start)
        clean_response = clean_response[start:end].strip()
    
    # Find JSON object if response has extra text
    if not clean_response.startswith('{'):
        json_start = clean_response.find('{')
        json_end = clean_response.rfind('}') + 1
        if json_start != -1 and json_end > json_start:
            clean_response = clean_response[json_start:json_end]
    
    # Try multiple parsing strategies
    strategies = [
        ("Original", clean_response),
        ("Basic cleanup", fix_common_json_issues(clean_response)),
        ("Enhanced repair", attempt_json_repair(clean_response)),
    ]
    
    for strategy_name, json_content in strategies:
        try:
            validation_result = json.loads(json_content)
            if strategy_name != "Original":
                print(f"✅ JSON parsing successful with {strategy_name}")
            return validation_result
        except json.JSONDecodeError as e:
            if strategy_name == "Original":
                print(f"❌ {strategy_name} JSON parsing failed: {e}")
                print(f"🔍 Error position: line {e.lineno}, column {e.colno}")
                
                # Show context around error
                lines = json_content.split('\n')
                if e.lineno <= len(lines):
                    error_line = lines[e.lineno - 1] if e.lineno > 0 else ""
                    print(f"🔍 Error line: {error_line}")
                    if e.colno > 0 and e.colno <= len(error_line):
                        print(f"🔍 Error position: {' ' * (e.colno - 1)}^")
                
                print(f"🔍 First 200 chars: {json_content[:200]}")
                print(f"🔍 Last 200 chars: {json_content[-200:]}")
            else:
                print(f"❌ {strategy_name} also failed: {e}")
    
    # If all strategies fail, try to manually extract key information
    print("🔧 Attempting manual information extraction...")
    try:
        manual_result = extract_validation_info_manually(clean_response)
        if manual_result:
            print("✅ Manual extraction successful")
            return manual_result
    except Exception as manual_error:
        print(f"❌ Manual extraction failed: {manual_error}")
    
    # Final fallback
    print("❌ All parsing strategies failed, using fallback result")
    return create_fallback_validation_result("All JSON parsing strategies failed")

def extract_validation_info_manually(response_text):
    """Manual extraction when JSON parsing fails"""
    try:
        result = {
            "validation_summary": {
                "data_quality_score": 0.0,
                "business_logic_score": 0.0,
                "overall_confidence": 0.0,
                "critical_issues": [],
                "warnings": []
            },
            "detailed_field_analysis": {},
            "corrected_data": {},
            "validation_metadata": {
                "timestamp": datetime.now().isoformat(),
                "validator_version": "manual_extraction_v1",
                "parsing_method": "manual"
            }
        }
        
        # Try to extract scores using regex
        score_patterns = [
            (r'data_quality_score["\']?\s*:\s*([0-9.]+)', 'data_quality_score'),
            (r'business_logic_score["\']?\s*:\s*([0-9.]+)', 'business_logic_score'),
            (r'overall_confidence["\']?\s*:\s*([0-9.]+)', 'overall_confidence')
        ]
        
        for pattern, score_name in score_patterns:
            match = re.search(pattern, response_text, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                result["validation_summary"][score_name] = min(1.0, max(0.0, score))
        
        # Try to extract issues
        if "critical_issues" in response_text.lower():
            issues_start = response_text.lower().find("critical_issues")
            issues_section = response_text[issues_start:issues_start + 500]
            # Simple extraction - this could be enhanced
            result["validation_summary"]["critical_issues"] = ["JSON parsing failed - manual extraction used"]
        
        return result
        
    except Exception as e:
        print(f"Manual extraction error: {e}")
        return None

def apply_validation_quality_checks(validation_result, source_data, target_data):
    """Apply additional quality checks to validation results"""
    
    # Check if validation result has required structure
    required_fields = ["validation_summary", "detailed_field_analysis"]
    
    for field in required_fields:
        if field not in validation_result:
            validation_result[field] = {}
    
    # Ensure validation scores are within valid range
    if "validation_summary" in validation_result:
        summary = validation_result["validation_summary"]
        for score_field in ["data_quality_score", "business_logic_score", "overall_confidence"]:
            if score_field in summary:
                score = summary[score_field]
                if not isinstance(score, (int, float)) or score < 0 or score > 1:
                    summary[score_field] = 0.0
    
    return validation_result

def count_transformation_rules(transformation_rules):
    """Count total number of transformation rules"""
    
    count = 0
    
    if "header_mapping" in transformation_rules:
        count += len(transformation_rules["header_mapping"])
    
    if "amounts_mapping" in transformation_rules:
        count += len(transformation_rules["amounts_mapping"])
    
    if "line_item_mapping" in transformation_rules:
        count += 1  # Count as one complex rule
    
    return count

def create_fallback_validation_result(error_message):
    """Create fallback validation result when main validation fails"""
    
    return {
        "validation_summary": {
            "overall_status": "VALIDATION_FAILED",
            "total_fields_validated": 0,
            "critical_errors": 1,
            "warnings": 0,
            "data_quality_score": 0.0,
            "business_logic_score": 0.0,
            "overall_confidence": 0.0
        },
        "error_details": {
            "error_message": error_message,
            "recommendation": "Please check data format and try again"
        },
        "detailed_field_analysis": [],
        "business_rule_validations": [],
        "critical_recommendations": [{
            "priority": "CRITICAL",
            "category": "validation_system_error",
            "issue": f"Validation system encountered an error: {error_message}",
            "recommendation": "Review input data format and ensure all required fields are present",
            "impact_if_not_fixed": "Cannot validate data quality - manual review required"
        }]
    }

def validate_invoice_transformation(source_data, transformation_rules, target_data, progress_callback=None, status_callback=None):
    """Enhanced validation using chain-of-thoughts methodology with progress tracking"""
    
    # Use the new enhanced validation function
    return execute_chain_of_thoughts_validation(source_data, transformation_rules, target_data, progress_callback, status_callback)

@traceable(name="gemini_api_call")
def call_gemini_api(prompt, context_data):
    """Call Gemini API for invoice validation with comprehensive context including feedback"""
    
    # Generate unique trace ID for this validation call
    trace_id = str(uuid.uuid4())[:8]
    
    try:
        print(f"🤖 Preparing LLM request with comprehensive context... (Trace: {trace_id})")
        
        # LangSmith: Log input metadata
        if st.session_state.get('langsmith_enabled', False):
            with trace(name="gemini_request_preparation", inputs={
                "trace_id": trace_id,
                "prompt_length": len(prompt) if prompt else 0,
                "context_components": list(context_data.keys()) if context_data else [],
                "model": "gemini-2.0-flash"
            }):
                print(f"📊 LangSmith: Logging request preparation (Trace: {trace_id})")
        
        # Validate context_data to prevent None errors
        if context_data is None:
            print("❌ Context data is None")
            return None
        
        # Log what's being passed to LLM
        context_components = []
        
        # Safely check for context components
        source_data = context_data.get('source_data', [])
        target_data = context_data.get('target_data', [])
        transformation_rules = context_data.get('transformation_rules', {})
        feedback_context = context_data.get('feedback_context')
        
        if source_data:
            context_components.append(f"📊 Source data ({len(source_data)} records)")
        if target_data:
            context_components.append(f"🎯 Target data ({len(target_data)} records)")
        if transformation_rules:
            context_components.append("⚙️ Transformation rules")
        if feedback_context:
            patterns_count = len(feedback_context.get('previous_expert_insights', {}).get('data_corruption_patterns', []))
            clarifications_count = len(feedback_context.get('previous_expert_insights', {}).get('business_rule_clarifications', []))
            context_components.append(f"🧠 Expert feedback context ({patterns_count} patterns, {clarifications_count} clarifications)")
        
        print(f"📤 Sending to LLM: {', '.join(context_components) if context_components else 'No valid context components'}")
        
        # Debug feedback context specifically
        if feedback_context:
            corruption_patterns = len(feedback_context.get('previous_expert_insights', {}).get('data_corruption_patterns', []))
            print(f"🧠 Feedback context details:")
            print(f"   - Data corruption patterns: {corruption_patterns}")
            print(f"   - Learning confidence: {feedback_context.get('learning_metadata', {}).get('learning_confidence', 0)}")
            if corruption_patterns > 0:
                patterns = feedback_context.get('previous_expert_insights', {}).get('data_corruption_patterns', [])
                for i, pattern in enumerate(patterns[:3]):  # Show first 3 patterns
                    print(f"   - Pattern {i+1}: {pattern.get('field_type', 'unknown')} -> {pattern.get('corruption_pattern', 'unknown')[:100]}...")
        
        # Validate we have minimum required data
        if not source_data and not target_data:
            print("❌ No source or target data available")
            return None
        
        # Check if API key is configured
        try:
            # Test if API is configured by trying to create a model
            model = genai.GenerativeModel('gemini-2.0-flash')
        except Exception as api_error:
            print(f"❌ Gemini API configuration error: {api_error}")
            return None
        
        # Generate content with Gemini
        generation_config = genai.types.GenerationConfig(
            temperature=0.1,
            top_p=0.8,
            top_k=10,
            max_output_tokens=8000,
        )
        
        # Configure safety settings
        safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH", 
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE"
            }
        ]
        
        # Combine prompt and ALL context data (including feedback)
        full_prompt = f"""{prompt}

<VALIDATION_DATA_AND_CONTEXT>
{json.dumps(context_data, indent=2)}
</VALIDATION_DATA_AND_CONTEXT>

**CRITICAL FEEDBACK LEARNING INSTRUCTIONS:**
If feedback_context is present in the data above, you MUST:

1. **Apply Data Corruption Patterns**: Look at previous_expert_insights.data_corruption_patterns and apply similar corrections to similar fields.
   - If you see phone number corrections (adding country codes, formatting), apply them to phone fields.
   - If you see customer name cleaning patterns, apply them to customer names.
   - If you see currency or calculation corrections, apply them to financial fields.

2. **Use Business Rule Clarifications**: Apply any business rules from previous_expert_insights.business_rule_clarifications.

3. **Implement Validation Improvements**: Follow methodology improvements from previous_expert_insights.validation_methodology_improvements.

4. **Reference Expert Corrections**: Learn from specific examples in previous_expert_insights.expert_corrections_examples.

**Example**: If previous feedback shows phone "97715551234" was corrected to "+977-9815551234" (adding country code prefix and separator), then apply the SAME pattern to similar phone numbers in current validation.

MANDATORY: If you find similar issues to those in the feedback context, you MUST apply the same corrections and reference the feedback pattern in your reasoning."""
        
        
        print(f"🧠 Feedback context included: {'Yes' if 'feedback_context' in context_data else 'No'}")
        
        # Debug feedback context details
        if 'feedback_context' in context_data:
            fb_ctx = context_data['feedback_context']
            print(f"📊 Feedback patterns available:")
            print(f"  - Data corruption patterns: {len(fb_ctx.get('previous_expert_insights', {}).get('data_corruption_patterns', []))}")
            print(f"  - Expert corrections: {len(fb_ctx.get('previous_expert_insights', {}).get('expert_corrections_examples', []))}")
            
            # Show specific patterns for debugging
            corruption_patterns = fb_ctx.get('previous_expert_insights', {}).get('data_corruption_patterns', [])
            if corruption_patterns:
                print(f"🔍 Corruption pattern examples for LLM:")
                for i, pattern in enumerate(corruption_patterns[:2]):  # Show first 2
                    print(f"  Pattern {i+1}: {pattern.get('field_type', 'unknown')} -> {pattern.get('corruption_pattern', 'unknown')[:100]}...")
        
        # LangSmith: Log the actual API call
        api_call_start = datetime.now()
        
        if st.session_state.get('langsmith_enabled', False):
            with trace(name="gemini_api_call", inputs={
                "trace_id": trace_id,
                "model": "gemini-2.0-flash",
                "prompt_tokens": len(full_prompt.split()),
                "temperature": 0.1,
                "max_output_tokens": 8000,
                "feedback_context_included": 'feedback_context' in context_data
            }):
                response = model.generate_content(
                    full_prompt,
                    generation_config=generation_config,
                    safety_settings=safety_settings
                )
        else:
            response = model.generate_content(
                full_prompt,
                generation_config=generation_config,
                safety_settings=safety_settings
            )
        
        api_call_duration = (datetime.now() - api_call_start).total_seconds()
        
        # Check if response was generated successfully
        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            if hasattr(candidate, 'finish_reason') and candidate.finish_reason == 1:  # STOP
                response_text = response.text
                
                # LangSmith: Log successful response
                if st.session_state.get('langsmith_enabled', False):
                    with trace(name="gemini_response_processing", outputs={
                        "trace_id": trace_id,
                        "response_length": len(response_text),
                        "response_tokens": len(response_text.split()),
                        "api_call_duration_seconds": api_call_duration,
                        "finish_reason": candidate.finish_reason,
                        "success": True
                    }):
                        print(f"📊 LangSmith: Logged successful response (Trace: {trace_id})")
                
                print(f"✅ LLM response received successfully (Duration: {api_call_duration:.2f}s, Trace: {trace_id})")
                return response_text
            else:
                error_msg = f"Gemini response incomplete, finish_reason: {candidate.finish_reason}"
                
                # LangSmith: Log error
                if st.session_state.get('langsmith_enabled', False):
                    with trace(name="gemini_error", outputs={
                        "trace_id": trace_id,
                        "error_type": "incomplete_response",
                        "finish_reason": candidate.finish_reason,
                        "api_call_duration_seconds": api_call_duration,
                        "success": False
                    }):
                        print(f"📊 LangSmith: Logged incomplete response error (Trace: {trace_id})")
                
                print(f"❌ {error_msg}")
                return None
        else:
            error_msg = "Gemini API returned empty response"
            
            # LangSmith: Log empty response error
            if st.session_state.get('langsmith_enabled', False):
                with trace(name="gemini_error", outputs={
                    "trace_id": trace_id,
                    "error_type": "empty_response",
                    "api_call_duration_seconds": api_call_duration,
                    "success": False
                }):
                    print(f"📊 LangSmith: Logged empty response error (Trace: {trace_id})")
            
            print(f"❌ {error_msg}")
            return None
            
    except Exception as e:
        error_details = str(e)
        
        # LangSmith: Log exception
        if st.session_state.get('langsmith_enabled', False):
            with trace(name="gemini_exception", outputs={
                "trace_id": trace_id,
                "error_type": "api_exception",
                "error_message": error_details,
                "success": False
            }):
                print(f"📊 LangSmith: Logged API exception (Trace: {trace_id})")
        
        print(f"❌ Gemini API Exception: {error_details}")
        return None

# ============================================================================
# SHOE FACTORY FEEDBACK ENGINE
# ============================================================================

class ShoeFactoryFeedbackEngine:
    """Manages feedback collection and context storage for shoe factory invoice validation"""
    
    def __init__(self, feedback_dir: str = "feedback_storage"):
        self.feedback_dir = feedback_dir
        self.feedback_file = os.path.join(feedback_dir, "shoe_factory_feedback.json")
        self.context_file = os.path.join(feedback_dir, "contexts", "shoe_factory_context.json")
        
        # Create directories if they don't exist
        os.makedirs(feedback_dir, exist_ok=True)
        os.makedirs(os.path.join(feedback_dir, "contexts"), exist_ok=True)
        
        # Initialize feedback storage
        self.feedback_entries = []
        self.feedback_context = {}
        self._load_existing_feedback()
        self._load_feedback_context()
    
    def _load_existing_feedback(self):
        """Load existing feedback from storage"""
        try:
            if os.path.exists(self.feedback_file):
                with open(self.feedback_file, 'r') as f:
                    self.feedback_entries = json.load(f)
            print(f"📚 Loaded {len(self.feedback_entries)} existing feedback entries")
        except Exception as e:
            print(f"⚠️ Could not load feedback: {e}")
            self.feedback_entries = []
    
    def _load_feedback_context(self):
        """Load feedback context for LLM enhancement"""
        try:
            if os.path.exists(self.context_file):
                with open(self.context_file, 'r') as f:
                    self.feedback_context = json.load(f)
                print(f"🧠 Loaded feedback context with {len(self.feedback_context.get('learned_patterns', []))} learned patterns")
            else:
                self.feedback_context = {
                    "learned_patterns": [],
                    "business_clarifications": [],
                    "validation_improvements": [],
                    "data_corruption_patterns": [],
                    "expert_corrections": [],
                    "last_updated": datetime.now().isoformat(),
                    "total_feedback_processed": 0
                }
        except Exception as e:
            print(f"⚠️ Could not load feedback context: {e}")
            self.feedback_context = {
                "learned_patterns": [],
                "business_clarifications": [],
                "validation_improvements": [],
                "data_corruption_patterns": [],
                "expert_corrections": [],
                "last_updated": datetime.now().isoformat(),
                "total_feedback_processed": 0
            }
    
    def _save_feedback_context(self):
        """Save updated feedback context to file"""
        try:
            self.feedback_context["last_updated"] = datetime.now().isoformat()
            with open(self.context_file, 'w') as f:
                json.dump(self.feedback_context, f, indent=2)
            print(f"💾 Saved feedback context with {len(self.feedback_context.get('learned_patterns', []))} patterns")
        except Exception as e:
            print(f"❌ Failed to save feedback context: {e}")
    
    def add_feedback(self, feedback_data: Dict[str, Any]):
        """Add new feedback entry and update context"""
        feedback_data['timestamp'] = datetime.now().isoformat()
        feedback_data['feedback_id'] = f"sf_{len(self.feedback_entries) + 1:04d}"
        
        # Add to feedback entries
        self.feedback_entries.append(feedback_data)
        
        # Update feedback context for LLM learning
        self._update_feedback_context(feedback_data)
        
        # Save both feedback and context
        self._save_feedback()
        self._save_feedback_context()
        
        print(f"✅ Added feedback {feedback_data['feedback_id']} and updated learning context")
    
    def _update_feedback_context(self, feedback_data: Dict[str, Any]):
        """Update feedback context with new learning from feedback"""
        
        # Extract expert corrections and add to context
        corrections = feedback_data.get('corrections', [])
        for correction in corrections:
            field_name = correction.get('field_name', '')
            issue_type = correction.get('issue_type', '')
            correction_note = correction.get('correction_note', '')
            
            correction_entry = {
                "field": field_name,
                "issue_type": issue_type,
                "correction": correction_note,
                "feedback_id": feedback_data.get('feedback_id', ''),
                "timestamp": feedback_data.get('timestamp', ''),
                "expert_rating": feedback_data.get('expert_rating', 'UNKNOWN')
            }
            
            # Smart classification based on field content and description
            issue_desc = feedback_data.get('issue_description', '').lower()
            solution_desc = feedback_data.get('solution_description', '').lower()
            combined_text = f"{issue_desc} {solution_desc} {correction_note.lower()}"
            
            if any(keyword in combined_text for keyword in ['corrupt', 'concatenat', 'clean', 'garbage', '@', 'encoding']):
                self.feedback_context["data_corruption_patterns"].append(correction_entry)
            elif any(keyword in combined_text for keyword in ['business', 'rule', 'logic', 'calculation', 'tax', 'currency']):
                self.feedback_context["business_clarifications"].append(correction_entry)
            elif any(keyword in combined_text for keyword in ['validation', 'accuracy', 'false', 'error', 'missed']):
                self.feedback_context["validation_improvements"].append(correction_entry)
            else:
                self.feedback_context["expert_corrections"].append(correction_entry)
        
        # Extract patterns from expert comments
        expert_comments = feedback_data.get('expert_comments', '')
        if expert_comments:
            pattern_entry = {
                "comment": expert_comments,
                "feedback_id": feedback_data.get('feedback_id', ''),
                "timestamp": feedback_data.get('timestamp', ''),
                "expert_rating": feedback_data.get('expert_rating', 'UNKNOWN')
            }
            
            if any(keyword in expert_comments.lower() for keyword in ['pattern', 'trend', 'common', 'frequent']):
                self.feedback_context["learned_patterns"].append(pattern_entry)
        
        # Add feedback from issue/solution descriptions if no corrections
        if not corrections and (feedback_data.get('issue_description') or feedback_data.get('solution_description')):
            issue_desc = feedback_data.get('issue_description', '')
            solution_desc = feedback_data.get('solution_description', '')
            
            general_feedback = {
                "issue": issue_desc,
                "solution": solution_desc,
                "feedback_id": feedback_data.get('feedback_id', ''),
                "timestamp": feedback_data.get('timestamp', ''),
                "expert_rating": feedback_data.get('expert_rating', 'UNKNOWN')
            }
            
            combined_text = f"{issue_desc} {solution_desc}".lower()
            
            if any(keyword in combined_text for keyword in ['corrupt', 'concatenat', 'clean', 'garbage']):
                self.feedback_context["data_corruption_patterns"].append(general_feedback)
            elif any(keyword in combined_text for keyword in ['business', 'rule', 'logic']):
                self.feedback_context["business_clarifications"].append(general_feedback)
            elif any(keyword in combined_text for keyword in ['validation', 'accuracy']):
                self.feedback_context["validation_improvements"].append(general_feedback)
            else:
                self.feedback_context["learned_patterns"].append(general_feedback)
        
        # Update metadata
        self.feedback_context["total_feedback_processed"] = len(self.feedback_entries)
        
        # Keep only most recent/relevant entries (limit to prevent context bloat)
        for key in ["learned_patterns", "business_clarifications", "validation_improvements", 
                   "data_corruption_patterns", "expert_corrections"]:
            if len(self.feedback_context[key]) > 20:  # Keep last 20 entries
                self.feedback_context[key] = self.feedback_context[key][-20:]
    
    def _save_feedback(self):
        """Save feedback entries to file"""
        try:
            with open(self.feedback_file, 'w') as f:
                json.dump(self.feedback_entries, f, indent=2)
        except Exception as e:
            print(f"❌ Failed to save feedback: {e}")
    
    def get_feedback_context_for_llm(self) -> Dict[str, Any]:
        """Get feedback context specifically formatted for LLM consumption"""
        
        if not self.feedback_context or self.feedback_context.get("total_feedback_processed", 0) == 0:
            return None
        
        # Format context for LLM
        llm_context = {
            "previous_expert_insights": {
                "data_corruption_patterns": [],
                "business_rule_clarifications": [],
                "validation_methodology_improvements": [],
                "expert_corrections_examples": []
            },
            "learning_metadata": {
                "total_feedback_processed": self.feedback_context.get("total_feedback_processed", 0),
                "context_last_updated": self.feedback_context.get("last_updated", ""),
                "learning_confidence": min(self.feedback_context.get("total_feedback_processed", 0) / 10.0, 1.0)
            }
        }
        
        # Add data corruption patterns
        for pattern in self.feedback_context.get("data_corruption_patterns", [])[-10:]:  # Last 10
            llm_context["previous_expert_insights"]["data_corruption_patterns"].append({
                "field_type": pattern.get("field", ""),
                "corruption_pattern": pattern.get("correction", ""),
                "expert_confidence": pattern.get("expert_rating", "")
            })
        
        # Add business clarifications
        for clarification in self.feedback_context.get("business_clarifications", [])[-10:]:
            llm_context["previous_expert_insights"]["business_rule_clarifications"].append({
                "rule_area": clarification.get("field", ""),
                "clarification": clarification.get("correction", ""),
                "expert_confidence": clarification.get("expert_rating", "")
            })
        
        # Add validation improvements
        for improvement in self.feedback_context.get("validation_improvements", [])[-10:]:
            llm_context["previous_expert_insights"]["validation_methodology_improvements"].append({
                "improvement_area": improvement.get("field", ""),
                "improvement_suggestion": improvement.get("correction", ""),
                "expert_confidence": improvement.get("expert_rating", "")
            })
        
        # Add expert correction examples
        for correction in self.feedback_context.get("expert_corrections", [])[-5:]:  # Last 5
            llm_context["previous_expert_insights"]["expert_corrections_examples"].append({
                "field": correction.get("field", ""),
                "issue_type": correction.get("issue_type", ""),
                "expert_correction": correction.get("correction", ""),
                "expert_confidence": correction.get("expert_rating", "")
            })
        
        return llm_context
    
    def get_feedback_summary(self) -> Dict[str, Any]:
        """Get summary of collected feedback"""
        if not self.feedback_entries:
            return {"total_feedback": 0, "message": "No feedback collected yet"}
        
        ratings = [f.get('expert_rating', 'UNKNOWN') for f in self.feedback_entries]
        rating_counts = {r: ratings.count(r) for r in set(ratings)}
        
        return {
            'total_feedback': len(self.feedback_entries),
            'rating_distribution': rating_counts,
            'latest_feedback': self.feedback_entries[-1] if self.feedback_entries else None,
            'learning_patterns_count': len(self.feedback_context.get('learned_patterns', [])),
            'context_file_path': self.context_file
        }

# Initialize feedback engine
if 'shoe_factory_feedback_engine' not in st.session_state:
    st.session_state.shoe_factory_feedback_engine = ShoeFactoryFeedbackEngine()

print("🧠 Shoe Factory validation system with feedback collection ready!")
print("📊 Enhanced validation function for invoice processing ready!")

# ============================================================================
# VALIDATION RESULTS TAB
# ============================================================================

with tab2:
    st.markdown('<h2 class="section-header">🔧 Validation Results</h2>', unsafe_allow_html=True)
    
    # Check if validation should start
    if st.session_state.get('validation_in_progress', False) and not st.session_state.get('validation_completed', False):
        st.info("🔄 Running validation...")
        
        # Create progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Check for available feedback
            feedback_engine = st.session_state.get('shoe_factory_feedback_engine')
            feedback_count = len(feedback_engine.feedback_entries) if feedback_engine else 0
            
            if feedback_count > 0:
                status_text.text(f"📚 Loading {feedback_count} expert feedback entries for enhanced validation...")
                progress_bar.progress(10)
                time.sleep(0.5)
            
            # Run validation with real-time progress
            status_text.text("🧠 Executing chain-of-thoughts validation with expert learning...")
            progress_bar.progress(25)
            
            # Create progress callbacks
            def update_progress(value):
                progress_bar.progress(value)
            
            def update_status(message):
                status_text.text(message)
            
            validation_result = validate_invoice_transformation(
                st.session_state.source_data,
                st.session_state.transformation_rules,
                st.session_state.target_data,
                progress_callback=update_progress,
                status_callback=update_status
            )
            
            progress_bar.progress(75)
            status_text.text("📊 Processing validation results...")
            
            # Store results
            st.session_state.validation_result = validation_result
            st.session_state.validation_completed = True
            st.session_state.validation_in_progress = False
            
            # Extract and store corrected data and validation logs for feedback dashboard
            corrected_data = validation_result.get('corrected_data', [])
            if not corrected_data:
                # If no corrected_data in result, use the original target_data as baseline
                corrected_data = st.session_state.target_data
            
            validation_logs = validation_result.get('validation_logs', [])
            if not validation_logs:
                # Create basic validation logs from validation details
                validation_logs = []
                validation_details = validation_result.get('validation_details', {})
                for record_idx, detail in enumerate(validation_details.get('field_validations', [])):
                    validation_logs.append({
                        'record_index': record_idx,
                        'field_name': detail.get('field_name', f'field_{record_idx}'),
                        'validation_status': detail.get('status', 'UNKNOWN'),
                        'validation_score': detail.get('score', 0),
                        'issues_found': detail.get('issues', []),
                        'recommendations': detail.get('recommendations', [])
                    })
            
            # Store for feedback dashboard and downloads
            st.session_state.corrected_data = corrected_data
            st.session_state.validation_logs = validation_logs
            
            progress_bar.progress(100)
            
            # Show feedback usage in completion message
            feedback_used = validation_result.get('metadata', {}).get('feedback_learning_enabled', False)
            feedback_entries_used = validation_result.get('metadata', {}).get('feedback_entries_used', 0)
            
            if feedback_used:
                status_text.text(f"✅ Validation completed with {feedback_entries_used} expert insights applied!")
            else:
                status_text.text("✅ Validation completed!")
            
            time.sleep(1)
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Validation failed: {str(e)}")
            st.session_state.validation_in_progress = False
    
    # Display validation results
    elif st.session_state.get('validation_completed', False) and 'validation_result' in st.session_state:
        validation_result = st.session_state.validation_result
        
        # Display Feedback Learning Status if available
        if 'feedback_application' in validation_result:
            feedback_app = validation_result['feedback_application']
            feedback_used = feedback_app.get('feedback_used', 'no')
            
            if feedback_used == 'yes':
                st.success("🧠 **Enhanced Validation with Expert Learning Applied**")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    patterns_applied = len(feedback_app.get('expert_patterns_applied', []))
                    st.metric("Expert Patterns Applied", patterns_applied)
                
                with col2:
                    clarifications_used = len(feedback_app.get('business_clarifications_used', []))
                    st.metric("Business Clarifications Used", clarifications_used)
                
                with col3:
                    improvements_impl = len(feedback_app.get('validation_improvements_implemented', []))
                    st.metric("Validation Improvements", improvements_impl)
                
                # Show detailed feedback application
                with st.expander("📚 Expert Feedback Application Details"):
                    if feedback_app.get('expert_patterns_applied'):
                        st.write("**Expert Patterns Applied:**")
                        for pattern in feedback_app['expert_patterns_applied']:
                            st.write(f"🔍 {pattern}")
                    
                    if feedback_app.get('business_clarifications_used'):
                        st.write("**Business Clarifications Used:**")
                        for clarification in feedback_app['business_clarifications_used']:
                            st.write(f"💡 {clarification}")
                    
                    if feedback_app.get('validation_improvements_implemented'):
                        st.write("**Validation Improvements Implemented:**")
                        for improvement in feedback_app['validation_improvements_implemented']:
                            st.write(f"⚡ {improvement}")
                    
                    if feedback_app.get('similar_corrections_referenced'):
                        st.write("**Similar Previous Corrections Referenced:**")
                        for correction in feedback_app['similar_corrections_referenced']:
                            st.write(f"📖 {correction}")
                
                # Show context file status
                feedback_engine = ShoeFactoryFeedbackEngine(feedback_dir="feedback_storage")
                context_file_path = feedback_engine.context_file
                if os.path.exists(context_file_path):
                    try:
                        with open(context_file_path, 'r') as f:
                            context_data = json.load(f)
                        
                        st.write("**📁 Persistent Context File Status:**")
                        st.write(f"📍 File: `{context_file_path}`")
                        
                        patterns_count = len(context_data.get('learned_patterns', []))
                        clarifications_count = len(context_data.get('business_clarifications', []))
                        improvements_count = len(context_data.get('validation_improvements', []))
                        
                        st.write(f"📊 **Context Statistics:**")
                        st.write(f"  • Learned Patterns: {patterns_count}")
                        st.write(f"  • Business Clarifications: {clarifications_count}")
                        st.write(f"  • Validation Improvements: {improvements_count}")
                        
                        if context_data.get('last_updated'):
                            st.write(f"  • Last Updated: {context_data['last_updated']}")
                            
                    except Exception as e:
                        st.write(f"⚠️ Context file status: Error reading ({e})")
                else:
                    st.write(f"ℹ️ Context file will be created at: `{context_file_path}`")
            else:
                st.info("🆕 **Baseline Validation** - No previous expert feedback available for learning")
        
        # Display Chain-of-Thoughts Analysis if available
        if 'chain_of_thoughts_analysis' in validation_result:
            st.subheader("🧠 Chain-of-Thoughts Analysis")
            
            cot_analysis = validation_result['chain_of_thoughts_analysis']
            
            # Source Data Quality Assessment
            if 'source_data_quality_assessment' in cot_analysis:
                with st.expander("📊 Source Data Quality Assessment", expanded=True):
                    quality_assessment = cot_analysis['source_data_quality_assessment']
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        quality_score = quality_assessment.get('overall_quality_score', 0.0)
                        st.metric("Data Quality Score", f"{quality_score:.2f}")
                    
                    with col2:
                        issues_count = len(quality_assessment.get('identified_issues', []))
                        st.metric("Quality Issues Detected", issues_count)
                    
                    # Show identified issues
                    if quality_assessment.get('identified_issues'):
                        st.write("**Identified Issues:**")
                        for issue in quality_assessment['identified_issues']:
                            st.write(f"⚠️ {issue}")
                    
                    # Show OCR artifacts
                    if quality_assessment.get('ocr_artifacts_detected'):
                        st.write("**OCR Artifacts Detected:**")
                        for artifact in quality_assessment['ocr_artifacts_detected']:
                            st.write(f"🔍 {artifact}")
            
            # Transformation Rule Analysis
            if 'transformation_rule_analysis' in cot_analysis:
                with st.expander("⚙️ Transformation Rule Analysis"):
                    rule_analysis = cot_analysis['transformation_rule_analysis']
                    
                    st.metric("Rules Parsed", rule_analysis.get('rules_parsed', 0))
                    
                    if rule_analysis.get('complex_transformations'):
                        st.write("**Complex Transformations Identified:**")
                        for transform in rule_analysis['complex_transformations']:
                            st.write(f"🔧 {transform}")
                    
                    if rule_analysis.get('potential_rule_conflicts'):
                        st.write("**Potential Rule Conflicts:**")
                        for conflict in rule_analysis['potential_rule_conflicts']:
                            st.write(f"⚠️ {conflict}")
            
            # Target Data Evaluation
            if 'target_data_evaluation' in cot_analysis:
                with st.expander("🎯 Target Data Evaluation"):
                    target_eval = cot_analysis['target_data_evaluation']
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        struct_status = target_eval.get('structural_integrity', 'UNKNOWN')
                        status_icon = "✅" if struct_status == "VALID" else "❌"
                        st.write(f"**Structural Integrity:** {status_icon} {struct_status}")
                    
                    with col2:
                        type_status = target_eval.get('data_type_consistency', 'UNKNOWN')
                        status_icon = "✅" if type_status == "VALID" else "❌"
                        st.write(f"**Data Type Consistency:** {status_icon} {type_status}")
                    
                    with col3:
                        logic_status = target_eval.get('business_logic_compliance', 'UNKNOWN')
                        status_icon = "✅" if logic_status == "VALID" else "❌"
                        st.write(f"**Business Logic:** {status_icon} {logic_status}")
        
        # Enhanced Validation Summary
        st.subheader("📊 Enhanced Validation Summary")
        
        summary = validation_result.get('validation_summary', {})
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            status = summary.get('overall_status', 'UNKNOWN')
            if status == "VALID":
                status_display = "🟢 VALID"
            elif status == "INVALID":
                status_display = "🔴 INVALID"
            elif status == "CRITICAL_ISSUES":
                status_display = "🚨 CRITICAL"
            elif status == "NEEDS_REVIEW":
                status_display = "🟡 REVIEW"
            else:
                status_display = f"❓ {status}"
            st.metric("Overall Status", status_display)
        
        with col2:
            st.metric("Fields Validated", summary.get('total_fields_validated', 0))
        
        with col3:
            critical_errors = summary.get('critical_errors', 0)
            st.metric("Critical Errors", f"🚨 {critical_errors}" if critical_errors > 0 else f"✅ {critical_errors}")
        
        with col4:
            data_quality_score = summary.get('data_quality_score', 0.0)
            st.metric("Data Quality Score", f"{data_quality_score:.2f}")
        
        with col5:
            confidence = summary.get('overall_confidence', 0.0)
            st.metric("Confidence Level", f"{confidence:.2f}")
        
        # Data Corruption Analysis
        if 'data_corruption_analysis' in validation_result:
            corruption_analysis = validation_result['data_corruption_analysis']
            
            if any(corruption_analysis.values()):  # If any corruption detected
                st.markdown("---")
                st.subheader("🔍 Data Corruption Analysis")
                
                corruption_tabs = st.tabs(["Cleaning Issues", "Concatenation Problems", "Encoding Errors", "Format Issues"])
                
                with corruption_tabs[0]:
                    cleaning_issues = corruption_analysis.get('cleaning_issues', [])
                    if cleaning_issues:
                        for issue in cleaning_issues:
                            st.warning(f"🧹 {issue}")
                    else:
                        st.success("✅ No cleaning issues detected")
                
                with corruption_tabs[1]:
                    concat_problems = corruption_analysis.get('concatenation_problems', [])
                    if concat_problems:
                        for problem in concat_problems:
                            st.error(f"🔗 {problem}")
                    else:
                        st.success("✅ No concatenation problems detected")
                
                with corruption_tabs[2]:
                    encoding_errors = corruption_analysis.get('character_encoding_errors', [])
                    if encoding_errors:
                        for error in encoding_errors:
                            st.error(f"📝 {error}")
                    else:
                        st.success("✅ No encoding errors detected")
                
                with corruption_tabs[3]:
                    format_issues = corruption_analysis.get('format_inconsistencies', [])
                    if format_issues:
                        for issue in format_issues:
                            st.warning(f"📋 {issue}")
                    else:
                        st.success("✅ No format inconsistencies detected")
        
        # Enhanced Field Analysis
        st.markdown("---")
        st.subheader("🔍 Detailed Field Analysis")
        
        field_validations = validation_result.get('detailed_field_analysis', [])
        
        if field_validations:
            for i, field in enumerate(field_validations):
                field_path = field.get('field_path', 'Unknown Field')
                validation_status = field.get('validation_status', 'UNKNOWN')
                confidence_score = field.get('confidence_score', 0.0)
                
                # Color code based on status
                if validation_status == "VALID":
                    status_display = "✅ VALID"
                elif validation_status == "INVALID":
                    status_display = "❌ INVALID"
                elif validation_status == "CRITICAL":
                    status_display = "🚨 CRITICAL"
                elif validation_status == "WARNING":
                    status_display = "⚠️ WARNING"
                else:
                    status_display = f"❓ {validation_status}"
                
                with st.expander(f"🏷️ {field_path} - {status_display} (Confidence: {confidence_score:.2f})", expanded=False):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Source Value:**", f"`{field.get('source_value', 'N/A')}`")
                        st.write("**Expected Result:**", f"`{field.get('expected_result', 'N/A')}`")
                        st.write("**Actual Result:**", f"`{field.get('actual_result', 'N/A')}`")
                    
                    with col2:
                        transformation_chain = field.get('transformation_chain', [])
                        if transformation_chain:
                            st.write("**Transformation Chain:**")
                            for rule in transformation_chain:
                                st.write(f"  → {rule}")
                        
                        business_impact = field.get('business_impact', 'NONE')
                        impact_color = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢", "NONE": "⚪"}.get(business_impact, "❓")
                        st.write(f"**Business Impact:** {impact_color} {business_impact}")
                    
                    # Step-by-step validation details
                    if 'step_by_step_validation' in field:
                        st.write("**Step-by-Step Validation:**")
                        steps = field['step_by_step_validation']
                        for step_name, step_details in steps.items():
                            step_status = step_details.get('status', 'UNKNOWN')
                            step_icon = "✅" if step_status == "VALID" else "❌"
                            st.write(f"  {step_icon} **{step_name}:** {step_details.get('rule', 'N/A')}")
                            st.write(f"    Input: `{step_details.get('input', 'N/A')}` → Output: `{step_details.get('output', 'N/A')}`")
                    
                    # Error details if any
                    if field.get('error_details'):
                        st.error(f"**Error:** {field['error_details']}")
                    
                    # Data corruption detection
                    if field.get('data_corruption_detected') == 'yes':
                        st.error("🚨 **Data corruption detected in this field**")
        
        else:
            st.info("No detailed field analysis available")
        
        # Business Rule Validations
        business_rules = validation_result.get('business_rule_validations', [])
        
        if business_rules:
            st.markdown("---")
            st.subheader("💼 Business Rule Validations")
            
            for rule in business_rules:
                rule_name = rule.get('rule_name', 'Unknown Rule')
                rule_status = rule.get('status', 'UNKNOWN')
                
                status_icon = "✅" if rule_status == "VALID" else "❌" if rule_status == "INVALID" else "⚠️"
                
                with st.expander(f"{status_icon} {rule_name} - {rule_status}"):
                    st.write("**Category:**", rule.get('rule_category', 'N/A'))
                    st.write("**Validation Method:**", rule.get('validation_method', 'N/A'))
                    st.write("**Expected Outcome:**", rule.get('expected_outcome', 'N/A'))
                    st.write("**Actual Outcome:**", rule.get('actual_outcome', 'N/A'))
                    
                    if 'financial_impact' in rule:
                        financial_impact = rule['financial_impact']
                        if financial_impact != 0:
                            st.error(f"� **Financial Impact:** ${financial_impact:,.2f}")
                        else:
                            st.success("💰 **Financial Impact:** No impact")
                    
                    if rule.get('details'):
                        st.write("**Details:**", rule['details'])
        
        # Critical Recommendations
        recommendations = validation_result.get('critical_recommendations', [])
        
        if recommendations:
            st.markdown("---")
            st.subheader("🚨 Critical Recommendations")
            
            for rec in recommendations:
                priority = rec.get('priority', 'LOW')
                category = rec.get('category', 'general')
                issue = rec.get('issue', 'No issue specified')
                recommendation = rec.get('recommendation', 'No recommendation provided')
                impact = rec.get('impact_if_not_fixed', 'Unknown impact')
                
                priority_color = {
                    "CRITICAL": "🚨",
                    "HIGH": "🔴", 
                    "MEDIUM": "🟡",
                    "LOW": "🟢"
                }.get(priority, "❓")
                
                with st.expander(f"{priority_color} {priority} Priority - {category}"):
                    st.error(f"**Issue:** {issue}")
                    st.info(f"**Recommendation:** {recommendation}")
                    st.warning(f"**Impact if not fixed:** {impact}")
        
        # Legacy field validations for backward compatibility
        legacy_field_validations = validation_result.get('field_validations', [])
        
        if field_validations:
            for i, field in enumerate(field_validations):
                with st.expander(f"🏷️ {field.get('target_field', 'Unknown Field')} - {field.get('status', 'UNKNOWN')}", expanded=False):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Source Field:**", field.get('source_field', 'N/A'))
                        st.write("**Transformation Rule:**", field.get('transformation_rule', 'N/A'))
                        st.write("**Expected Value:**", field.get('expected_value', 'N/A'))
                    
                    with col2:
                        st.write("**Actual Value:**", field.get('actual_value', 'N/A'))
                        st.write("**Status:**", field.get('status', 'UNKNOWN'))
                        st.write("**Score:**", f"{field.get('validation_score', 0.0):.1f}/10")
                    
                    if field.get('issue_description'):
                        st.warning(f"**Issue:** {field.get('issue_description')}")
                    
                    if field.get('recommendation'):
                        st.info(f"**Recommendation:** {field.get('recommendation')}")
        
        # Business rule checks
        business_rules = validation_result.get('business_rule_checks', [])
        if business_rules:
            st.markdown("---")
            st.subheader("⚖️ Business Rule Validation")
            
            for rule in business_rules:
                status_icon = "✅" if rule.get('status') == "VALID" else "❌"
                impact = rule.get('impact', 'UNKNOWN')
                impact_color = "🔴" if impact == "HIGH" else "🟡" if impact == "MEDIUM" else "🟢"
                
                st.write(f"{status_icon} **{rule.get('rule_name', 'Unknown Rule')}** {impact_color} {impact}")
                st.write(f"   ↳ {rule.get('details', 'No details available')}")
        
        # Recommendations
        recommendations = validation_result.get('recommendations', [])
        if recommendations:
            st.markdown("---")
            st.subheader("💡 Recommendations")
            
            for i, rec in enumerate(recommendations, 1):
                st.write(f"{i}. {rec}")
        
        # Comprehensive Validation Log Viewer
        st.markdown("---")
        st.subheader("Full Validation Log")
        
        # Get the full validation result for comprehensive display
        full_validation_data = validation_result
        
        # Create tabs for different log views
        log_tabs = st.tabs(["Raw LLM Response", "Structured Analysis", "Field-by-Field Details", "Chain-of-Thoughts"])
        
        with log_tabs[0]:
            st.markdown("**Complete LLM Response:**")
            if 'raw_llm_response' in validation_result:
                st.code(validation_result['raw_llm_response'], language='json')
            else:
                # Show the entire validation result as a formatted JSON
                try:
                    formatted_result = json.dumps(validation_result, indent=2, ensure_ascii=False)
                    st.code(formatted_result, language='json')
                except Exception as e:
                    st.text(str(validation_result))
        
        with log_tabs[1]:
            st.markdown("**Structured Validation Analysis:**")
            
            # Show validation summary
            if 'validation_summary' in validation_result:
                st.json(validation_result['validation_summary'])
            
            # Show metadata
            if 'metadata' in validation_result:
                st.markdown("**Metadata:**")
                st.json(validation_result['metadata'])
            
            # Show any additional structured data
            structured_keys = ['data_corruption_analysis', 'business_rule_validations', 'critical_recommendations']
            for key in structured_keys:
                if key in validation_result:
                    st.markdown(f"**{key.replace('_', ' ').title()}:**")
                    st.json(validation_result[key])
        
        with log_tabs[2]:
            st.markdown("**Detailed Field-by-Field Validation:**")
            
            # Enhanced field analysis display
            detailed_analysis = validation_result.get('detailed_field_analysis', [])
            if detailed_analysis:
                for idx, field_data in enumerate(detailed_analysis):
                    field_name = field_data.get('field_name', f'Field {idx+1}')
                    validation_status = field_data.get('validation_status', 'UNKNOWN')
                    
                    # Color-coded status
                    status_colors = {
                        'VALID': '🟢',
                        'INVALID': '🔴', 
                        'WARNING': '🟡',
                        'CORRECTED': '🔵',
                        'CRITICAL': '🚨'
                    }
                    status_icon = status_colors.get(validation_status, '⚪')
                    
                    with st.expander(f"{status_icon} {field_name} - {validation_status}"):
                        # Complete field data in structured format
                        st.json(field_data)
            else:
                st.info("No detailed field analysis available in this validation result.")
        
        with log_tabs[3]:
            st.markdown("**Chain-of-Thoughts Analysis:**")
            
            # Show the chain of thoughts if available
            if 'chain_of_thoughts_analysis' in validation_result:
                cot_data = validation_result['chain_of_thoughts_analysis']
                
                # Display each section of chain of thoughts
                for section_name, section_data in cot_data.items():
                    st.markdown(f"**{section_name.replace('_', ' ').title()}:**")
                    st.json(section_data)
            else:
                st.info("No chain-of-thoughts analysis available in this validation result.")
        
        # Export full log option
        st.markdown("---")
        st.markdown("**Export Full Validation Log:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # JSON export
            full_log_json = json.dumps(validation_result, indent=2, ensure_ascii=False)
            st.download_button(
                label="Download Full Log (JSON)",
                data=full_log_json,
                file_name=f"validation_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        with col2:
            # Human-readable export
            readable_log = f"""Shoe Factory Validation Log
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

VALIDATION SUMMARY:
{json.dumps(validation_result.get('validation_summary', {}), indent=2)}

DETAILED FIELD ANALYSIS:
{json.dumps(validation_result.get('detailed_field_analysis', []), indent=2)}

BUSINESS RULE VALIDATIONS:
{json.dumps(validation_result.get('business_rule_validations', []), indent=2)}

FULL VALIDATION DATA:
{json.dumps(validation_result, indent=2, ensure_ascii=False)}
"""
            st.download_button(
                label="Download Readable Log (TXT)",
                data=readable_log,
                file_name=f"validation_log_readable_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
    
    else:
        st.info("No validation results available. Please upload files and start validation from the 'Upload Files' tab.")

# ============================================================================
# HUMAN FEEDBACK TAB
# ============================================================================

with tab3:
    st.markdown('<h2 class="section-header">👥 Feedback Dashboard</h2>', unsafe_allow_html=True)
    
    # LangSmith Monitoring Dashboard
    if st.session_state.get('langsmith_enabled', False):
        st.markdown("---")
        st.subheader("📊 LangSmith Monitoring Dashboard")
        
        langsmith_client = st.session_state.get('langsmith_client')
        project_name = st.session_state.get('langsmith_project', 'shoe-factory-validator')
        
        if langsmith_client:
            try:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("🔍 LangSmith Status", "✅ Active")
                    st.write(f"**Project:** {project_name}")
                
                with col2:
                    # Show session traces count (estimated)
                    if 'langsmith_traces' not in st.session_state:
                        st.session_state.langsmith_traces = 0
                    st.metric("📋 Session Traces", st.session_state.langsmith_traces)
                
    
                
                
                
                # LangSmith Features Overview
                with st.expander("📈 LangSmith Features Active", expanded=False):
                    st.write("**Monitoring Features:**")
                    
                    feature_col1, feature_col2 = st.columns(2)
                    
                    with feature_col1:
                        st.write("✅ **Request/Response Tracing**")
                        st.write("• Full prompt logging")
                        st.write("• Response content capture")
                        st.write("• Token usage tracking")
                        st.write("")
                        st.write("✅ **Performance Monitoring**")
                        st.write("• API call duration")
                        st.write("• Success/failure rates")
                        st.write("• Error categorization")
                    
                    with feature_col2:
                        st.write("✅ **Cost Tracking**")
                        st.write("• Token consumption")
                        st.write("• API usage metrics")
                        st.write("• Session cost estimation")
                        st.write("")
                        st.write("✅ **Error Monitoring**")
                        st.write("• Exception logging")
                        st.write("• Failure analysis")
                        st.write("• Debug information")
                
                # Quick Actions
                st.markdown("**Quick Actions:**")
                action_col1, action_col2 = st.columns(2)
                
                with action_col1:
                    if st.button("🔗 Open LangSmith Dashboard"):
                        st.write("**LangSmith Dashboard URL:**")
                        st.code(f"https://smith.langchain.com/projects/{project_name}")
                        st.info("Copy the URL above to view detailed traces in LangSmith")
                
                with action_col2:
                    if st.button("📊 Export Trace Summary"):
                        # Calculate estimated cost
                        validation_count = len(st.session_state.get('validation_logs', []))
                        estimated_cost = validation_count * 0.002  # Rough estimate per validation
                        
                        trace_summary = {
                            "project": project_name,
                            "session_traces": st.session_state.get('langsmith_traces', 0),
                            "validation_count": validation_count,
                            "estimated_cost": estimated_cost,
                            "timestamp": datetime.now().isoformat()
                        }
                        st.download_button(
                            "💾 Download Trace Summary",
                            json.dumps(trace_summary, indent=2),
                            f"langsmith_trace_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            "application/json"
                        )
                
            except Exception as e:
                st.error(f"❌ Error accessing LangSmith dashboard: {str(e)}")
                st.info("💡 Check your LangSmith API key and project name")
        
        st.markdown("---")
    
    if st.session_state.get('validation_completed', False) and 'validation_result' in st.session_state:
        corrected_data = st.session_state.get('corrected_data', [])
        validation_logs = st.session_state.get('validation_logs', [])
        
        if corrected_data:
            st.info("💡 **Direct Editing**: Review and correct fields from each validated target record. Only edit what needs fixing!")
            
            # Show summary stats
            col1, col2, col3 = st.columns(3)
            col1.metric("📋 Total Records", len(corrected_data))
            col2.metric("🔧 Total Fields", sum(len(record) for record in corrected_data))
            col3.metric("🔍 Validation Logs", len(validation_logs))
            
            st.markdown("---")
            st.markdown("### 🔧 Edit Corrected Target Records")
            
            # Process each corrected target record
            for record_idx, record in enumerate(corrected_data):
                with st.expander(f"📋 Record {record_idx + 1} - {len(record)} fields", expanded=False):
                    st.markdown(f"**Record {record_idx + 1} Details:**")
                    
                    # Create editable fields for each field in the record
                    edited_record = {}
                    correction_needed = False
                    
                    # Two columns for better layout
                    field_col1, field_col2 = st.columns(2)
                    
                    field_keys = list(record.keys())
                    mid_point = len(field_keys) // 2
                    
                    with field_col1:
                        for field_name in field_keys[:mid_point]:
                            current_value = record[field_name]
                            
                            # Create editable field
                            if isinstance(current_value, dict):
                                display_value = json.dumps(current_value, indent=2)
                                edited_value = st.text_area(
                                    f"📝 {field_name}",
                                    value=display_value,
                                    height=100,
                                    key=f"edit_{record_idx}_{field_name}"
                                )
                                try:
                                    edited_record[field_name] = json.loads(edited_value)
                                except:
                                    edited_record[field_name] = current_value
                            else:
                                edited_value = st.text_input(
                                    f"📝 {field_name}",
                                    value=str(current_value),
                                    key=f"edit_{record_idx}_{field_name}"
                                )
                                edited_record[field_name] = edited_value
                            
                            # Check if value was changed
                            if str(edited_value) != str(current_value):
                                correction_needed = True
                    
                    with field_col2:
                        for field_name in field_keys[mid_point:]:
                            current_value = record[field_name]
                            
                            # Create editable field
                            if isinstance(current_value, dict):
                                display_value = json.dumps(current_value, indent=2)
                                edited_value = st.text_area(
                                    f"📝 {field_name}",
                                    value=display_value,
                                    height=100,
                                    key=f"edit_{record_idx}_{field_name}"
                                )
                                try:
                                    edited_record[field_name] = json.loads(edited_value)
                                except:
                                    edited_record[field_name] = current_value
                            else:
                                edited_value = st.text_input(
                                    f"📝 {field_name}",
                                    value=str(current_value),
                                    key=f"edit_{record_idx}_{field_name}"
                                )
                                edited_record[field_name] = edited_value
                            
                            # Check if value was changed
                            if str(edited_value) != str(current_value):
                                correction_needed = True
                    
                    # Feedback fields (simplified - no ratings)
                    st.markdown("---")
                    st.markdown("**� Feedback (optional):**")
                    
                    feedback_col1, feedback_col2 = st.columns(2)
                    
                    with feedback_col1:
                        issue_description = st.text_area(
                            "What was the issue?",
                            key=f"issue_desc_{record_idx}",
                            height=60,
                            help="Briefly describe what was wrong with this record",
                            placeholder="e.g., Wrong data transformation, missing business rule..."
                        )
                    
                    with feedback_col2:
                        solution_description = st.text_area(
                            "How was it fixed?",
                            key=f"solution_desc_{record_idx}",
                            height=60,
                            help="Explain your corrections",
                            placeholder="e.g., Changed field X because..., Updated transformation logic..."
                        )
                    
                    # Save changes button
                    if st.button(f"💾 Save Changes for Record {record_idx + 1}", key=f"save_{record_idx}"):
                        # Update the corrected data in session state
                        st.session_state.corrected_data[record_idx] = edited_record
                        
                        # Save feedback if provided
                        if issue_description or solution_description:
                            # Convert changes_made to corrections format
                            corrections = []
                            changes_made = {field: {"old": record[field], "new": edited_record[field]} 
                                          for field in record.keys() 
                                          if str(record[field]) != str(edited_record[field])}
                            
                            for field_name, change in changes_made.items():
                                corrections.append({
                                    "field_name": field_name,
                                    "issue_type": "field_correction",
                                    "correction_note": f"Changed '{change['old']}' to '{change['new']}'. {solution_description}",
                                    "old_value": change['old'],
                                    "new_value": change['new']
                                })
                            
                            feedback_data = {
                                "record_index": record_idx,
                                "expert_comments": f"Issue: {issue_description}. Solution: {solution_description}",
                                "corrections": corrections,
                                "changes_made": changes_made,
                                "issue_description": issue_description,
                                "solution_description": solution_description,
                                "expert_rating": "MEDIUM",  # Default rating
                                "feedback_timestamp": datetime.now().isoformat()
                            }
                            
                            # Append to feedback context
                            if hasattr(st.session_state, 'shoe_factory_feedback_engine'):
                                st.session_state.shoe_factory_feedback_engine.add_feedback(feedback_data)
                        
                        st.success(f"✅ **Changes saved for Record {record_idx + 1}!** The corrected data has been updated.")
                        if correction_needed:
                            st.info("💡 **Download Updated Results**: Go to the 'Download Results' tab to get the latest corrected data.")
                        st.rerun()
        else:
            st.info("ℹ️ No corrected data available. Please run validation first.")
    else:
        st.info("ℹ️ Please run validation first to access the feedback dashboard.")

# ============================================================================
# ANALYTICS TAB - REMOVED (simplified as requested)
# ============================================================================

# ============================================================================
# DOWNLOAD TAB
# ============================================================================
# DOWNLOAD TAB
# ============================================================================

with tab4:
    st.markdown('<h2 class="section-header">💾 Download Results</h2>', unsafe_allow_html=True)
    
    if st.session_state.get('validation_completed', False):
        corrected_data = st.session_state.get('corrected_data', [])
        validation_logs = st.session_state.get('validation_logs', [])
        
        st.subheader("📁 Available Downloads")
        
        # Download options for corrected target data
        if corrected_data:
            st.markdown("### 🎯 Corrected Target Data")
            
            download_col1, download_col2, download_col3 = st.columns(3)
            
            with download_col1:
                # JSON download
                corrected_json = json.dumps(corrected_data, indent=2)
                st.download_button(
                    label="� Download JSON",
                    data=corrected_json,
                    file_name=f"corrected_target_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
            with download_col2:
                # TXT download
                corrected_txt = json.dumps(corrected_data, indent=2)
                st.download_button(
                    label="� Download TXT",
                    data=corrected_txt,
                    file_name=f"corrected_target_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            with download_col3:
                # CSV download
                try:
                    # Flatten nested structures for CSV
                    flattened_data = []
                    for record in corrected_data:
                        flat_record = {}
                        for key, value in record.items():
                            if isinstance(value, dict):
                                for subkey, subvalue in value.items():
                                    flat_record[f"{key}_{subkey}"] = str(subvalue)
                            else:
                                flat_record[key] = str(value)
                        flattened_data.append(flat_record)
                    
                    df = pd.DataFrame(flattened_data)
                    csv_data = df.to_csv(index=False).encode('utf-8')
                    
                    st.download_button(
                        label="� Download CSV",
                        data=csv_data,
                        file_name=f"corrected_target_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                except Exception as e:
                    st.caption("CSV conversion not available for this data structure")
        
        # Download options for validation logs
        if validation_logs:
            st.markdown("### 📋 Validation Logs")
            
            log_col1, log_col2, log_col3 = st.columns(3)
            
            with log_col1:
                # JSON download for logs
                logs_json = json.dumps(validation_logs, indent=2)
                st.download_button(
                    label="📄 Download JSON",
                    data=logs_json,
                    file_name=f"validation_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
            with log_col2:
                # TXT download for logs
                logs_txt = json.dumps(validation_logs, indent=2)
                st.download_button(
                    label="📝 Download TXT",
                    data=logs_txt,
                    file_name=f"validation_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            with log_col3:
                # CSV download for logs
                try:
                    logs_df = pd.DataFrame(validation_logs)
                    logs_csv = logs_df.to_csv(index=False).encode('utf-8')
                    
                    st.download_button(
                        label="Download CSV",
                        data=logs_csv,
                        file_name=f"validation_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                except Exception as e:
                    st.caption("CSV conversion not available for this data structure")
        
        # Preview section
        st.markdown("---")
        st.subheader("Preview Results")
        
        if corrected_data:
            with st.expander("Preview Corrected Target Data", expanded=False):
                st.json(corrected_data)
                st.caption(f"Total records: {len(corrected_data)}")
        
        if validation_logs:
            with st.expander("Preview Validation Logs", expanded=False):
                # Enhanced preview showing detailed corrections and reasoning
                for i, log_entry in enumerate(validation_logs):
                    record_idx = log_entry.get('record_index', i)
                    st.markdown(f"### Record {record_idx + 1}")
                    
                    # Show validation summary
                    validation_status = log_entry.get('validation_status', 'UNKNOWN')
                    validation_score = log_entry.get('validation_score', 0.0)
                    data_quality_score = log_entry.get('data_quality_score', 0.0)
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Validation Status", validation_status)
                    col2.metric("Validation Score", f"{validation_score:.2f}")
                    col3.metric("Data Quality", f"{data_quality_score:.2f}")
                    
                    # Show corrections made
                    corrections_made = log_entry.get('corrections_made', [])
                    if corrections_made:
                        st.markdown("**Corrections Made:**")
                        for correction in corrections_made:
                            field_name = correction.get('field', 'Unknown Field')
                            original_value = correction.get('original_value', 'N/A')
                            corrected_value = correction.get('corrected_value', 'N/A')
                            reason = correction.get('reason', 'No reason provided')
                            
                            st.markdown(f"""
                            - **{field_name}**: 
                              - Original: `{original_value}`
                              - Corrected: `{corrected_value}`
                              - Reason: {reason}
                            """)
                    
                    # Show field analysis
                    field_analysis = log_entry.get('field_analysis', [])
                    if field_analysis:
                        st.markdown("**Field-by-Field Analysis:**")
                        for field in field_analysis:
                            field_name = field.get('field_name', 'Unknown')
                            validation_status = field.get('validation_status', 'UNKNOWN')
                            source_value = field.get('source_value', 'N/A')
                            expected_result = field.get('expected_result', 'N/A')
                            actual_result = field.get('actual_result', 'N/A')
                            
                            status_icon = {
                                'VALID': '✅',
                                'INVALID': '❌',
                                'WARNING': '⚠️',
                                'CORRECTED': '🔧',
                                'CRITICAL': '🚨'
                            }.get(validation_status, '❓')
                            
                            st.markdown(f"""
                            {status_icon} **{field_name}** ({validation_status})
                            - Source: `{source_value}`
                            - Expected: `{expected_result}`
                            - Actual: `{actual_result}`
                            """)
                            
                            # Show transformation chain if available
                            transformation_applied = field.get('transformation_applied', [])
                            if transformation_applied:
                                st.markdown(f"  - Transformations: {' → '.join(transformation_applied)}")
                    
                    # Show issues found
                    issues_found = log_entry.get('issues_found', [])
                    if issues_found:
                        st.markdown("**Issues Found:**")
                        for issue in issues_found:
                            issue_type = issue.get('issue_type', 'UNKNOWN')
                            description = issue.get('description', 'No description')
                            severity = issue.get('severity', 'MEDIUM')
                            
                            severity_color = {
                                'HIGH': '🔴',
                                'MEDIUM': '🟡',
                                'LOW': '🟢'
                            }.get(severity, '⚪')
                            
                            st.markdown(f"- {severity_color} **{issue_type}**: {description}")
                    
                    # Show recommendations
                    recommendations = log_entry.get('recommendations', [])
                    if recommendations:
                        st.markdown("**Recommendations:**")
                        for rec in recommendations:
                            priority = rec.get('priority', 'MEDIUM')
                            recommendation = rec.get('recommendation', 'No recommendation')
                            
                            priority_color = {
                                'CRITICAL': '🚨',
                                'HIGH': '🔴',
                                'MEDIUM': '🟡',
                                'LOW': '🟢'
                            }.get(priority, '⚪')
                            
                            st.markdown(f"- {priority_color} **{priority}**: {recommendation}")
                    
                    # Show chain-of-thoughts if available
                    chain_of_thoughts = log_entry.get('chain_of_thoughts', {})
                    if chain_of_thoughts:
                        with st.expander(f"Chain-of-Thoughts Analysis for Record {record_idx + 1}"):
                            st.json(chain_of_thoughts)
                    
                    # Show raw LLM response if available
                    raw_response = log_entry.get('raw_llm_response')
                    if raw_response:
                        with st.expander(f"Raw LLM Response for Record {record_idx + 1}"):
                            st.code(raw_response, language='json')
                    
                    st.markdown("---")
                
                st.caption(f"Total log entries: {len(validation_logs)}")
        
        if not corrected_data and not validation_logs:
            st.warning("⚠️ No corrected data or validation logs available for download.")
    
    else:
        st.info("ℹ️ Run validation to generate downloadable results.")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>👟 <strong>Shoe Factory Data Validator</strong> - Powered by Google Gemini AI</p>
    <p>🔧 Built for validating invoice processing transformations with business rule compliance</p>
</div>
""", unsafe_allow_html=True)
